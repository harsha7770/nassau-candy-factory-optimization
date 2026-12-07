"""Nassau Candy Distributor: Factory Reallocation & Shipping Optimization Dashboard."""

from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    ARTIFACTS_DIR,
    FACTORIES,
    PROCESSED_DIR,
    PRODUCT_FACTORY_MAP,
    SHIP_MODES,
)
from src.optimization import (
    build_before_after_summary,
    generate_network_recommendations,
    simulate_factory_candidates,
)

st.set_page_config(
    page_title="Nassau Candy | Factory Reallocation & Shipping Optimizer",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme-adaptive CSS: uses translucent tints + inherited text color so all cards
# remain razor-sharp in BOTH Dark Mode and Light Mode.
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(120deg, #241336 0%, #4b2354 55%, #1b7f79 100%);
        padding: 1.35rem 1.75rem;
        border-radius: 12px;
        color: #ffffff !important;
        margin-bottom: 0.9rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.7rem;
        font-weight: 700;
        color: #ffffff !important;
        letter-spacing: -0.01em;
    }
    .main-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.94rem;
        color: #f0ebf5 !important;
    }
    .kpi-card {
        background: rgba(126, 87, 194, 0.11);
        border: 1px solid rgba(179, 157, 219, 0.30);
        border-left: 5px solid #9575cd;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 700;
        opacity: 0.82;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0.15rem 0;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #26a69a;
        font-weight: 600;
    }
    .kpi-help {
        font-size: 0.74rem;
        opacity: 0.75;
        margin-top: 0.2rem;
    }
    .selection-strip {
        background: rgba(38, 166, 154, 0.10);
        border: 1px solid rgba(38, 166, 154, 0.32);
        border-left: 5px solid #26a69a;
        border-radius: 8px;
        padding: 0.65rem 1.0rem;
        margin-top: 0.7rem;
        margin-bottom: 0.4rem;
        font-size: 0.90rem;
    }
    .callout-problem {
        background: rgba(229, 57, 53, 0.13);
        border: 1px solid rgba(239, 83, 80, 0.42);
        border-left: 5px solid #ef5350;
        border-radius: 8px;
        padding: 0.95rem 1.15rem;
    }
    .callout-solution {
        background: rgba(38, 166, 154, 0.13);
        border: 1px solid rgba(38, 166, 154, 0.42);
        border-left: 5px solid #26a69a;
        border-radius: 8px;
        padding: 0.95rem 1.15rem;
    }
    .alert-box-high {
        background: rgba(229, 57, 53, 0.14);
        border: 1px solid rgba(239, 83, 80, 0.38);
        border-left: 4px solid #ef5350;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        margin-bottom: 0.55rem;
    }
    .alert-box-med {
        background: rgba(255, 167, 38, 0.14);
        border: 1px solid rgba(255, 167, 38, 0.38);
        border-left: 4px solid #ffa726;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        margin-bottom: 0.55rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_clean_data() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "cleaned_shipments.csv")


@st.cache_data
def load_precomputed() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS_DIR / "precomputed_counterfactuals.parquet")


@st.cache_data
def load_predictor_lookup() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS_DIR / "live_predictor_lookup.parquet")


@st.cache_data
def load_static_artifacts():
    model_comp = pd.read_csv(ARTIFACTS_DIR / "model_comparison.csv")
    test_preds = pd.read_csv(ARTIFACTS_DIR / "test_predictions.csv")
    route_clusters = pd.read_csv(ARTIFACTS_DIR / "route_clusters.csv")
    rp_clusters = pd.read_csv(ARTIFACTS_DIR / "region_product_clusters.csv")
    with open(ARTIFACTS_DIR / "modeling_summary.json", encoding="utf-8") as f:
        model_sum = json.load(f)
    with open(ARTIFACTS_DIR / "clustering_summary.json", encoding="utf-8") as f:
        cluster_sum = json.load(f)
    with open(PROCESSED_DIR / "prep_summary.json", encoding="utf-8") as f:
        prep_sum = json.load(f)
    return model_comp, test_preds, route_clusters, rp_clusters, model_sum, cluster_sum, prep_sum


@st.cache_data
def compute_recommendations(
    speed_weight: float,
    freight_multiplier: float,
    regions: tuple[str, ...],
    ship_modes: tuple[str, ...],
):
    if (
        abs(speed_weight - 0.50) < 1e-6
        and abs(freight_multiplier - 1.0) < 1e-6
        and len(regions) == 4
        and len(ship_modes) == 4
    ):
        prod_rec = pd.read_csv(ARTIFACTS_DIR / "product_recommendations.csv")
        rp_rec = pd.read_csv(ARTIFACTS_DIR / "region_product_recommendations.csv")
        with open(ARTIFACTS_DIR / "optimization_kpis.json", encoding="utf-8") as f:
            kpis = json.load(f)
        return prod_rec, rp_rec, kpis

    df = load_clean_data()
    pre_df = load_precomputed()
    return generate_network_recommendations(
        df,
        speed_weight=speed_weight,
        ship_mode_filter=list(ship_modes),
        region_filter=list(regions),
        precomputed_df=pre_df,
        freight_multiplier=freight_multiplier,
    )


def _format_action_badge(row: pd.Series) -> str:
    if row["Risk Level"] == "High":
        return "High Risk / Protect Margin"
    if not row.get("Reallocate", row["Current Factory"] != row["Recommended Factory"]):
        return "Retain Baseline"
    if row["Confidence Score"] < 65:
        return "Pilot First (Low Sample)"
    return "Reassign Now"


def _add_flow_arcs(
    fig: go.Figure,
    origin_lat: float,
    origin_lon: float,
    dest_df: pd.DataFrame,
    color: str,
    name: str,
    dash: str = "solid",
) -> None:
    lats: List[float | None] = []
    lons: List[float | None] = []
    for _, r in dest_df.iterrows():
        lats.extend([origin_lat, float(r["lat"]), None])
        lons.extend([origin_lon, float(r["lon"]), None])
    fig.add_trace(
        go.Scattergeo(
            lat=lats,
            lon=lons,
            mode="lines",
            line=dict(width=1.5, color=color, dash=dash),
            opacity=0.62,
            name=name,
            hoverinfo="skip",
        )
    )


def main() -> None:
    df = load_clean_data()
    pre_df = load_precomputed()
    pred_lookup = load_predictor_lookup()
    model_comp, test_preds, route_clusters, rp_clusters, model_sum, cluster_sum, prep_sum = load_static_artifacts()

    st.markdown(
        """
        <div class="main-header">
            <h1>Nassau Candy Distributor: Factory Reallocation & Shipping Optimization</h1>
            <p>E-Commerce & Wholesale Fulfillment Analytics | Prepared by Undi Chandra Harsha (Data Analyst Intern)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("How to Read & Use This Dashboard (Quick Guide)", expanded=False):
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown(
                """
                **1. Problem Diagnosis**
                - Static assignments lock every product to 1 plant.
                - **68.3%** of shipments come from a non-nearest factory (**+1,190 km** excess haul/order).
                - Arizona & Georgia plants carry **96.6%** of volume.
                """
            )
        with g2:
            st.markdown(
                """
                **2. Methodology Pipeline**
                - **Data Prep:** Recovered true `0–8d` lead times & geocoded `654` US/CA postal zones.
                - **Predictive ML:** Random Forest (`CV R² = 0.687`) + tier distance transit calibration.
                - **Clustering & Optimizer:** K-Means slow-route clustering + speed/profit optimization.
                """
            )
        with g3:
            st.markdown(
                """
                **3. Interactive Controls**
                - Use **Product Selector** to inspect any SKU in the Simulator & Active Banner.
                - Filter **Region** & **Ship Mode** to isolate lanes.
                - Slide **Optimization Priority** (Profit ↔ Speed) & **Freight Stress-Test** to test sensitivity.
                """
            )

    # Sidebar Controls
    st.sidebar.header("Decision Controls")
    all_products = sorted(df["Product Name"].unique().tolist())
    selected_product = st.sidebar.selectbox(
        "Product Selector",
        options=all_products,
        index=all_products.index("Wonka Bar - Milk Chocolate") if "Wonka Bar - Milk Chocolate" in all_products else 0,
        help="Updates the Active Product Banner, Factory Optimization Simulator, and defaults in What-If & Predictor.",
    )

    all_regions = sorted(df["Region"].unique().tolist())
    if "reg_pills" not in st.session_state:
        st.session_state["reg_pills"] = all_regions
    if "mode_pills" not in st.session_state:
        st.session_state["mode_pills"] = list(SHIP_MODES)

    def _reset_sidebar_filters() -> None:
        st.session_state["reg_pills"] = all_regions
        st.session_state["mode_pills"] = list(SHIP_MODES)
        st.session_state["prio_slider"] = 50
        st.session_state["freight_slider"] = 1.0

    selected_regions = st.sidebar.pills(
        "Region Selector (Click to Toggle)",
        options=all_regions,
        selection_mode="multi",
        key="reg_pills",
        help="Click any region button to turn it ON or OFF.",
    )

    selected_ship_modes = st.sidebar.pills(
        "Ship Mode Filter (Click to Toggle)",
        options=SHIP_MODES,
        selection_mode="multi",
        key="mode_pills",
        help="Click any ship mode button to turn it ON or OFF.",
    )

    priority_pct = st.sidebar.slider(
        "Optimization Priority (Profit vs. Speed)",
        min_value=0,
        max_value=100,
        value=50,
        step=5,
        key="prio_slider",
        help="0% = Pure Profit Savings | 50% = Balanced | 100% = Pure Lead-Time Speed",
    )
    speed_weight = priority_pct / 100.0
    st.sidebar.caption(
        f"Active Objective: **{priority_pct}% Speed & Risk** vs. **{100 - priority_pct}% Profit Impact**"
    )

    freight_multiplier = st.sidebar.slider(
        "Freight Rate Stress-Test (Multiplier)",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.1,
        key="freight_slider",
        help="Stress-test profit impact against carrier inflation (1.0x = baseline, 1.5x = +50% freight cost).",
    )

    top_n = st.sidebar.slider("Top-N Recommendations to Display", min_value=5, max_value=30, value=12, step=1)
    st.sidebar.button("Reset All Filters", on_click=_reset_sidebar_filters, width="stretch")

    if not selected_regions or not selected_ship_modes:
        st.warning("No Region or Ship Mode is currently active. Toggle at least one button in the sidebar or click below to restore all filters.")
        st.button("Restore All Regions & Ship Modes", on_click=_reset_sidebar_filters)
        st.stop()

    filtered_df = df[
        df["Region"].isin(selected_regions) & df["Ship Mode"].isin(selected_ship_modes)
    ].copy()

    prod_rec_df, rp_rec_df, kpis = compute_recommendations(
        speed_weight=speed_weight,
        freight_multiplier=freight_multiplier,
        regions=tuple(selected_regions),
        ship_modes=tuple(selected_ship_modes),
    )

    # Top 4 Required KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">1. Lead Time Reduction (Operational Gain)</div>
                <div class="kpi-value">{kpis.get('lead_time_reduction_pct', 0):.2f}%</div>
                <div class="kpi-sub">{kpis.get('baseline_avg_lead_time_days', 0):.2f}d → {kpis.get('recommended_avg_lead_time_days', 0):.2f}d avg</div>
                <div class="kpi-help">-{kpis.get('distance_reduction_pct', 0):.1f}% avg distance ({kpis.get('baseline_avg_distance_km', 0):,.0f} → {kpis.get('recommended_avg_distance_km', 0):,.0f} km)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-left-color:#26a69a;">
                <div class="kpi-label">2. Profit Impact Stability (Financial Safety)</div>
                <div class="kpi-value">{kpis.get('profit_impact_stability_pct', 0):.1f}%</div>
                <div class="kpi-sub">+${kpis.get('total_freight_savings_usd', 0):,.2f} freight saved (+{kpis.get('net_profit_uplift_pct', 0):.1f}% net)</div>
                <div class="kpi-help">Net Profit: ${kpis.get('baseline_net_profit_usd', 0):,.0f} → ${kpis.get('recommended_net_profit_usd', 0):,.0f} (@{freight_multiplier:.1f}x rate)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-left-color:#42a5f5;">
                <div class="kpi-label">3. Scenario Confidence Score (Reliability)</div>
                <div class="kpi-value">{kpis.get('scenario_confidence_score', 0):.1f} / 100</div>
                <div class="kpi-sub">{model_sum['best_model']} (CV R²={model_comp.iloc[0]['cv_r2_mean']:.3f})</div>
                <div class="kpi-help">Weighted by sample support, model R², & route proximity</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-left-color:#ffa726;">
                <div class="kpi-label">4. Recommendation Coverage (Scalability)</div>
                <div class="kpi-value">{kpis.get('recommendation_coverage_pct', 0):.1f}%</div>
                <div class="kpi-sub">{kpis.get('n_reallocated_lanes', 0)} of {kpis.get('n_total_lanes', 0)} lanes optimized</div>
                <div class="kpi-help">{kpis.get('total_orders_evaluated', 0):,} active orders in filtered scope</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Active Product Quick-Diagnostic Strip
    sel_prod_row = prod_rec_df[prod_rec_df["Product Name"] == selected_product]
    prod_slice_global = filtered_df[filtered_df["Product Name"] == selected_product]
    if not sel_prod_row.empty and not prod_slice_global.empty:
        sp = sel_prod_row.iloc[0]
        sp_margin = float(prod_slice_global["gross_margin_pct"].mean())
        badge = _format_action_badge(sp)
        st.markdown(
            f"""
            <div class="selection-strip">
                <strong>Active Product Focus:</strong> <code>{selected_product}</code>
                &nbsp;|&nbsp; <strong>Origin:</strong> {sp['Current Factory']}
                &nbsp;|&nbsp; <strong>Orders:</strong> {int(sp['Orders']):,}
                &nbsp;|&nbsp; <strong>Gross Margin:</strong> {sp_margin:.1f}%
                &nbsp;|&nbsp; <strong>Single-Plant Verdict:</strong> {badge} ({sp['Action']}, {sp['Lead Time Reduction (%)']:+.1f}% LT, ${sp['Freight Savings ($)']:+,.2f} freight)
                &nbsp;|&nbsp; <strong>Risk:</strong> {sp['Risk Level']}
            </div>
            """,
            unsafe_allow_html=True,
        )

    work_orders, mode_summary, workload_df = build_before_after_summary(
        pre_df,
        rp_rec_df,
        ship_mode_filter=selected_ship_modes,
        region_filter=selected_regions,
        freight_multiplier=freight_multiplier,
    )

    tab_ov, tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Executive Overview & EDA",
            "1. Factory Optimization Simulator",
            "2. What-If Scenario Analysis",
            "3. Recommendation Dashboard",
            "4. Risk & Impact Panel",
            "ML Models & Route Clusters",
        ]
    )

    with tab_ov:
        st.subheader("Executive Diagnostic: Static Factory Rules vs. Regional Allocation")
        col_p, col_s = st.columns(2)
        with col_p:
            st.markdown(
                """
                <div class="callout-problem">
                    <strong>Current Static Assignment Bottlenecks</strong>
                    <ul style="margin-top:0.45rem; margin-bottom:0;">
                        <li><strong>Overloaded Coastal Hubs:</strong> 96.6% of orders ship from just 2 plants (Arizona 55.8%, Georgia 40.7%).</li>
                        <li><strong>Cross-Country Excess Haul:</strong> 68.34% of orders ship from a non-nearest factory (+1,190 km excess distance/order).</li>
                        <li><strong>Margin Erosion:</strong> Baseline linehaul freight ($36,323) consumes 38.9% of gross profit ($93,403).</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_s:
            st.markdown(
                f"""
                <div class="callout-solution">
                    <strong>Recommended Multi-Hub Reallocation Impact (Filtered Scope)</strong>
                    <ul style="margin-top:0.45rem; margin-bottom:0;">
                        <li><strong>Lead Time Gain:</strong> Drops {kpis.get('baseline_avg_lead_time_days', 0):.2f}d → {kpis.get('recommended_avg_lead_time_days', 0):.2f}d (<strong>-{kpis.get('lead_time_reduction_pct', 0):.2f}%</strong>).</li>
                        <li><strong>Freight Mileage Cut:</strong> Drops {kpis.get('baseline_avg_distance_km', 0):,.0f} km → {kpis.get('recommended_avg_distance_km', 0):,.0f} km (<strong>-{kpis.get('distance_reduction_pct', 0):.1f}%</strong>).</li>
                        <li><strong>Financial Impact:</strong> Saves <strong>${kpis.get('total_freight_savings_usd', 0):,.2f}</strong> in freight with <strong>{kpis.get('profit_impact_stability_pct', 0):.1f}%</strong> profit stability (@{freight_multiplier:.1f}x rate).</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Reference Context from Nassau Candy (nassaucandy.com)", expanded=False):
            r_c1, r_c2 = st.columns(2)
            with r_c1:
                st.markdown(
                    """
                    **Real-World Footprint & Scale ([nassaucandy.com](https://www.nassaucandy.com/))**
                    - **HQ & Primary Plant:** Hicksville, NY (chocolate-covered confections, fudge, roasted nuts, fruit slices).
                    - **6 Regional Distribution Centers:** Hicksville (NY), Livonia (MI), West Palm Beach (FL), Dallas (TX), Hayward (CA), and Santa Fe Springs (CA).
                    - **Catalog Breadth:** 25,000+ wholesale SKUs spanning bulk candy, chocolates, private-label (*Clever Candy®*, *Nancy Adams®*), and national brands (including *NERDs*).
                    """
                )
            with r_c2:
                st.markdown(
                    """
                    **Cold-Chain & Chocolate Melt-Risk Connection**
                    - **Refrigerated Fleet & Cold Packing:** Nassau Candy uses refrigerated trucks, insulated packaging, and cold packs to protect meltable chocolates in warm climates.
                    - **Why This Optimization Matters:** Since **96.6%** of orders in this dataset are **Chocolate Wonka Bars**, eliminating 3,300+ km cross-country hauls (`-54.4%` average distance) directly lowers warm-weather melt exposure, cold-pack surcharge costs, and refrigerated truck transit times.
                    """
                )

        st.markdown("#### Data Preparation & Forensic Audit Pipeline")
        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Raw Dataset Rows", f"{prep_sum['raw_rows']:,}", "18 raw fields")
        a2.metric("Clean Validated Rows", f"{prep_sum['clean_rows']:,}", f"{prep_sum['outliers_removed']} IQR outliers removed (>8d)")
        a3.metric("Date Anomaly Fixed", "0–8 Days", f"Recovered from {prep_sum['raw_diff_min_days']}–{prep_sum['raw_diff_max_days']}d shift")
        a4.metric("Postal Geocoding", "654 ZIP/FSAs", "0 missing coordinates (US+CA)")
        a5.metric("Encoded Feature Matrix", "10,192 × 40", "StandardScaler + OneHotEncoder")

        st.markdown("#### Factory Utilization & Spatial Misalignment (Filtered Scope)")
        e1, e2 = st.columns(2)
        with e1:
            if not workload_df.empty:
                fig_wl = px.bar(
                    workload_df,
                    x="Factory",
                    y="Orders",
                    color="Scenario",
                    barmode="group",
                    text="Orders",
                    color_discrete_map={"Current Baseline": "#9e9e9e", "Recommended Multi-Hub": "#26a69a"},
                    title="Order Volume Rebalancing Across the 5 Factories (Before vs. After)",
                    height=380,
                )
                fig_wl.update_traces(textposition="outside")
                fig_wl.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_wl, width="stretch")
        with e2:
            fac_dist_eda = (
                filtered_df.groupby("Origin Factory", as_index=False)
                .agg(
                    Nearest_Baseline=("nearest_factory_dist_km", "mean"),
                    Excess_Haul=("excess_distance_km", "mean"),
                )
            )
            fig_ex = go.Figure()
            fig_ex.add_trace(
                go.Bar(
                    name="Nearest-Factory Baseline (km)",
                    y=fac_dist_eda["Origin Factory"],
                    x=fac_dist_eda["Nearest_Baseline"],
                    orientation="h",
                    marker_color="#26a69a",
                )
            )
            fig_ex.add_trace(
                go.Bar(
                    name="Avoidable Excess Haul (km)",
                    y=fac_dist_eda["Origin Factory"],
                    x=fac_dist_eda["Excess_Haul"],
                    orientation="h",
                    marker_color="#ffa726",
                )
            )
            fig_ex.update_layout(
                barmode="stack",
                title="Actual Distance = Nearest Baseline + Avoidable Excess Haul",
                xaxis_title="Average Haversine Distance (km)",
                height=380,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_ex, width="stretch")

        reg_fin = (
            filtered_df.groupby(["Region", "Division"], as_index=False)
            .agg(Orders=("Row ID", "count"), Sales=("Sales", "sum"), Gross_Profit=("Gross Profit", "sum"))
        )
        fig_reg_fin = px.bar(
            reg_fin,
            x="Region",
            y="Gross_Profit",
            color="Division",
            barmode="stack",
            title="Gross Profit ($) by Destination Region & Product Division",
            height=330,
        )
        fig_reg_fin.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_reg_fin, width="stretch")

    # Module 1: Factory Optimization Simulator
    with tab1:
        st.subheader(f"Module 1: Factory Optimization Simulator - {selected_product}")
        prod_slice = filtered_df[filtered_df["Product Name"] == selected_product]
        baseline_factory = PRODUCT_FACTORY_MAP[selected_product]["factory"]
        baseline_div = PRODUCT_FACTORY_MAP[selected_product]["division"]

        if prod_slice.empty:
            st.info("No orders match the selected Product + Region + Ship Mode filters.")
        else:
            sim_candidates = simulate_factory_candidates(
                prod_slice,
                speed_weight=speed_weight,
                precomputed_df=pre_df,
                freight_multiplier=freight_multiplier,
            )
            best_cand = sim_candidates.iloc[0]

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Current Origin Factory", baseline_factory, f"Division: {baseline_div}")
            m2.metric("Optimal Candidate", best_cand["candidate_factory"], f"Score: {best_cand['composite_score']:.1f}/100")
            m3.metric(
                "Predicted Lead Time",
                f"{best_cand['sim_lead_time_days']:.2f} d",
                f"{-best_cand['lead_time_reduction_days']:+.2f} d ({best_cand['lead_time_reduction_pct']:+.1f}%)",
                delta_color="inverse",
            )
            m4.metric(
                "Avg Haul Distance",
                f"{best_cand['sim_distance_km']:,.0f} km",
                f"{-best_cand['distance_reduction_km']:+,.0f} km ({best_cand['distance_reduction_pct']:+.1f}%)",
                delta_color="inverse",
            )
            m5.metric(
                "Net Profit Impact",
                f"${best_cand['sim_net_profit_usd']:,.2f}",
                f"${best_cand['net_profit_delta_usd']:+,.2f} vs baseline",
            )

            col_l, col_r = st.columns([1.02, 1.18])
            with col_l:
                fig_sim = go.Figure()
                fig_sim.add_trace(
                    go.Bar(
                        name="Baseline Current Factory (d)",
                        x=sim_candidates["candidate_factory"],
                        y=sim_candidates["curr_lead_time_days"],
                        marker_color="#9e9e9e",
                    )
                )
                fig_sim.add_trace(
                    go.Bar(
                        name="Simulated Candidate (d)",
                        x=sim_candidates["candidate_factory"],
                        y=sim_candidates["sim_lead_time_days"],
                        marker_color=[
                            "#26a69a" if f == best_cand["candidate_factory"] else "#7e57c2"
                            for f in sim_candidates["candidate_factory"]
                        ],
                        text=sim_candidates["sim_lead_time_days"].round(2),
                        textposition="outside",
                    )
                )
                fig_sim.update_layout(
                    title="Predicted Lead Time Across All 5 Factories",
                    barmode="group",
                    yaxis_title="Expected Lead Time (Days)",
                    yaxis_range=[0, max(sim_candidates["curr_lead_time_days"].max(), sim_candidates["sim_lead_time_days"].max()) * 1.24],
                    height=410,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_sim, width="stretch")

            with col_r:
                cust_pts = (
                    prod_slice.groupby(["State/Province", "Region"], as_index=False)
                    .agg(lat=("cust_lat", "mean"), lon=("cust_lon", "mean"), orders=("Row ID", "count"))
                )
                fig_map = px.scatter_geo(
                    cust_pts,
                    lat="lat",
                    lon="lon",
                    size="orders",
                    color="Region",
                    hover_name="State/Province",
                    scope="north america",
                    title=f"Shipping Flow Arcs: Current ({baseline_factory}) vs. Optimal ({best_cand['candidate_factory']})",
                    height=410,
                    opacity=0.75,
                )
                top_dests = cust_pts.sort_values("orders", ascending=False).head(15)
                _add_flow_arcs(
                    fig_map,
                    FACTORIES[baseline_factory]["lat"],
                    FACTORIES[baseline_factory]["lon"],
                    top_dests,
                    color="#ef5350",
                    name=f"Current Flow ({baseline_factory})",
                    dash="dot",
                )
                if best_cand["candidate_factory"] != baseline_factory:
                    _add_flow_arcs(
                        fig_map,
                        FACTORIES[best_cand["candidate_factory"]]["lat"],
                        FACTORIES[best_cand["candidate_factory"]]["lon"],
                        top_dests,
                        color="#26a69a",
                        name=f"Recommended Flow ({best_cand['candidate_factory']})",
                        dash="solid",
                    )
                fac_df = pd.DataFrame(
                    [
                        {
                            "Factory": fname,
                            "lat": meta["lat"],
                            "lon": meta["lon"],
                            "Role": (
                                "Recommended"
                                if fname == best_cand["candidate_factory"]
                                else ("Current" if fname == baseline_factory else "Candidate")
                            ),
                        }
                        for fname, meta in FACTORIES.items()
                    ]
                )
                fig_map.add_trace(
                    go.Scattergeo(
                        lat=fac_df["lat"],
                        lon=fac_df["lon"],
                        text=fac_df["Factory"] + " [" + fac_df["Role"] + "]",
                        mode="markers+text",
                        textposition="top center",
                        marker=dict(
                            size=13,
                            symbol="diamond",
                            color=[
                                "#26a69a" if r == "Recommended" else ("#ef5350" if r == "Current" else "#9575cd")
                                for r in fac_df["Role"]
                            ],
                            line=dict(width=1.5, color="white"),
                        ),
                        name="Factories",
                    )
                )
                fig_map.update_geos(fitbounds="locations", showcountries=True, countrycolor="#888888", bgcolor="rgba(0,0,0,0)")
                fig_map.update_layout(paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_map, width="stretch")

            # Profit Sensitivity Curve across Freight Multipliers (0.5x to 2.0x)
            p_l, p_r = st.columns([1.0, 1.15])
            with p_l:
                mults = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
                sens_rows = []
                total_gp_slice = float(sim_candidates["total_gross_profit_usd"].iloc[0])
                for _, sr in sim_candidates.iterrows():
                    base_fr_1x = float(sr["sim_freight_usd"]) / max(freight_multiplier, 1e-6)
                    for m_val in mults:
                        sens_rows.append(
                            {
                                "Freight Multiplier": f"{m_val:.2f}x",
                                "MultiplierNum": m_val,
                                "Factory": sr["candidate_factory"],
                                "Net Profit ($)": round(total_gp_slice - base_fr_1x * m_val, 2),
                            }
                        )
                sens_df = pd.DataFrame(sens_rows)
                fig_sens = px.line(
                    sens_df,
                    x="MultiplierNum",
                    y="Net Profit ($)",
                    color="Factory",
                    markers=True,
                    title="Profit Sensitivity Curve (Net Profit vs. Freight Cost Multiplier)",
                    height=350,
                )
                fig_sens.add_hline(y=0, line_dash="dash", line_color="#ef5350", annotation_text="Break-Even ($0)")
                fig_sens.add_vline(x=freight_multiplier, line_dash="dot", line_color="#26a69a")
                fig_sens.update_layout(
                    xaxis_title="Freight Rate Multiplier",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_sens, width="stretch")

            with p_r:
                st.markdown("#### Candidate Factory Comparison Matrix")
                display_cols = [
                    "rank",
                    "candidate_factory",
                    "sim_lead_time_days",
                    "lead_time_reduction_pct",
                    "sim_distance_km",
                    "freight_savings_usd",
                    "sim_net_profit_usd",
                    "profit_impact_stability",
                    "confidence_score",
                    "composite_score",
                    "risk_level",
                ]
                st.dataframe(sim_candidates[display_cols], width="stretch", hide_index=True, height=305)

    # Module 2: What-If Scenario Analysis
    with tab2:
        st.subheader("Module 2: What-If Scenario Analysis - Current vs. Recommended & Custom Assignments")

        with st.container(border=True):
            st.markdown("#### Custom What-If Assignment Tester (Interactive Override)")
            wi1, wi2, wi3 = st.columns(3)
            with wi1:
                wi_product = st.selectbox("Test Product", options=all_products, index=all_products.index(selected_product), key="wi_prod")
            with wi2:
                if "wi_reg" not in st.session_state:
                    st.session_state["wi_reg"] = list(selected_regions)
                else:
                    valid_wi = [r for r in st.session_state["wi_reg"] if r in selected_regions]
                    st.session_state["wi_reg"] = valid_wi if valid_wi else list(selected_regions)
                wi_regions = st.pills(
                    "Target Region(s)",
                    options=selected_regions,
                    selection_mode="multi",
                    key="wi_reg",
                )
            with wi3:
                wi_factory = st.selectbox("Manual Target Factory", options=list(FACTORIES.keys()), key="wi_fac")

            wi_slice = filtered_df[(filtered_df["Product Name"] == wi_product) & (filtered_df["Region"].isin(wi_regions))]
            if wi_slice.empty:
                st.info("No shipments match that custom Product + Region slice.")
            else:
                wi_sim = simulate_factory_candidates(
                    wi_slice,
                    speed_weight=speed_weight,
                    precomputed_df=pre_df,
                    freight_multiplier=freight_multiplier,
                )
                orig_fac = PRODUCT_FACTORY_MAP[wi_product]["factory"]
                row_curr = wi_sim[wi_sim["candidate_factory"] == orig_fac].iloc[0]
                row_man = wi_sim[wi_sim["candidate_factory"] == wi_factory].iloc[0]
                row_auto = wi_sim.iloc[0]

                comp_tbl = pd.DataFrame(
                    [
                        {
                            "Scenario": f"Current Baseline ({orig_fac})",
                            "Avg Lead Time (d)": row_curr["sim_lead_time_days"],
                            "Avg Distance (km)": row_curr["sim_distance_km"],
                            "Freight Cost ($)": row_curr["sim_freight_usd"],
                            "Net Profit ($)": row_curr["sim_net_profit_usd"],
                            "Profit Stability (%)": row_curr["profit_impact_stability"],
                            "Risk Level": row_curr["risk_level"],
                        },
                        {
                            "Scenario": f"Manual Target ({wi_factory})",
                            "Avg Lead Time (d)": row_man["sim_lead_time_days"],
                            "Avg Distance (km)": row_man["sim_distance_km"],
                            "Freight Cost ($)": row_man["sim_freight_usd"],
                            "Net Profit ($)": row_man["sim_net_profit_usd"],
                            "Profit Stability (%)": row_man["profit_impact_stability"],
                            "Risk Level": row_man["risk_level"],
                        },
                        {
                            "Scenario": f"Auto-Recommended ({row_auto['candidate_factory']})",
                            "Avg Lead Time (d)": row_auto["sim_lead_time_days"],
                            "Avg Distance (km)": row_auto["sim_distance_km"],
                            "Freight Cost ($)": row_auto["sim_freight_usd"],
                            "Net Profit ($)": row_auto["sim_net_profit_usd"],
                            "Profit Stability (%)": row_auto["profit_impact_stability"],
                            "Risk Level": row_auto["risk_level"],
                        },
                    ]
                )
                st.dataframe(comp_tbl, width="stretch", hide_index=True)

        if rp_rec_df.empty or work_orders.empty:
            st.info("No data available for current filter selection.")
        else:
            reg_comp = (
                rp_rec_df.groupby("Region", as_index=False)
                .apply(
                    lambda g: pd.Series(
                        {
                            "Orders": g["Orders"].sum(),
                            "Baseline Lead Time (d)": np.average(g["Curr Lead Time (d)"], weights=g["Orders"]),
                            "Recommended Lead Time (d)": np.average(g["Rec Lead Time (d)"], weights=g["Orders"]),
                            "Baseline Distance (km)": np.average(g["Curr Dist (km)"], weights=g["Orders"]),
                            "Recommended Distance (km)": np.average(g["Rec Dist (km)"], weights=g["Orders"]),
                            "Freight Savings ($)": g["Freight Savings ($)"].sum(),
                        }
                    ),
                    include_groups=False,
                )
            )

            c_left, c_right = st.columns(2)
            with c_left:
                fig_reg_lt = go.Figure()
                fig_reg_lt.add_trace(
                    go.Bar(
                        name="Current Assignment",
                        x=reg_comp["Region"],
                        y=reg_comp["Baseline Lead Time (d)"],
                        marker_color="#9e9e9e",
                        text=reg_comp["Baseline Lead Time (d)"].round(2),
                        textposition="outside",
                    )
                )
                fig_reg_lt.add_trace(
                    go.Bar(
                        name="Recommended Reallocation",
                        x=reg_comp["Region"],
                        y=reg_comp["Recommended Lead Time (d)"],
                        marker_color="#7e57c2",
                        text=reg_comp["Recommended Lead Time (d)"].round(2),
                        textposition="outside",
                    )
                )
                fig_reg_lt.update_layout(
                    title="Lead-Time Improvement by Region (Days)",
                    barmode="group",
                    yaxis_title="Avg Lead Time (Days)",
                    yaxis_range=[0, reg_comp["Baseline Lead Time (d)"].max() * 1.2],
                    height=370,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_reg_lt, width="stretch")

            with c_right:
                fig_mode = go.Figure()
                fig_mode.add_trace(
                    go.Bar(
                        name="Current Assignment",
                        x=mode_summary["Ship Mode"],
                        y=mode_summary["Baseline_LT"],
                        marker_color="#ffa726",
                        text=mode_summary["Baseline_LT"].round(2),
                        textposition="outside",
                    )
                )
                fig_mode.add_trace(
                    go.Bar(
                        name="Recommended Reallocation",
                        x=mode_summary["Ship Mode"],
                        y=mode_summary["Recommended_LT"],
                        marker_color="#26a69a",
                        text=mode_summary["Recommended_LT"].round(2),
                        textposition="outside",
                    )
                )
                fig_mode.update_layout(
                    title="Lead-Time Improvement by Ship Mode (Days)",
                    barmode="group",
                    yaxis_title="Avg Lead Time (Days)",
                    yaxis_range=[0, mode_summary["Baseline_LT"].max() * 1.2],
                    height=370,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_mode, width="stretch")

            d_left, d_right = st.columns(2)
            with d_left:
                dist_shift = pd.DataFrame(
                    {
                        "Lead Time (Days)": np.concatenate(
                            [work_orders["ml_curr_lt"].to_numpy(), work_orders["sim_rec_lt"].to_numpy()]
                        ),
                        "Scenario": (["Current Baseline"] * len(work_orders))
                        + (["Recommended Multi-Hub"] * len(work_orders)),
                    }
                )
                fig_hist = px.histogram(
                    dist_shift,
                    x="Lead Time (Days)",
                    color="Scenario",
                    barmode="overlay",
                    nbins=28,
                    opacity=0.60,
                    color_discrete_map={"Current Baseline": "#ffa726", "Recommended Multi-Hub": "#26a69a"},
                    title="Order-Level Lead-Time Distribution Shift",
                    height=360,
                )
                fig_hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_hist, width="stretch")

            with d_right:
                total_gp = float(work_orders["Gross Profit"].sum())
                base_fr = float(work_orders["curr_freight_adj"].sum())
                sav_fr = float(work_orders["curr_freight_adj"].sum() - work_orders["sim_rec_freight"].sum())
                opt_net = total_gp - base_fr + sav_fr
                fig_wf = go.Figure(
                    go.Waterfall(
                        orientation="v",
                        measure=["absolute", "relative", "relative", "total"],
                        x=["Gross Profit", "Baseline Freight", "Reallocation Savings", "Optimized Net Profit"],
                        y=[total_gp, -base_fr, sav_fr, opt_net],
                        text=[f"${total_gp:,.0f}", f"-${base_fr:,.0f}", f"+${sav_fr:,.0f}", f"${opt_net:,.0f}"],
                        textposition="outside",
                        increasing={"marker": {"color": "#26a69a"}},
                        decreasing={"marker": {"color": "#ef5350"}},
                        totals={"marker": {"color": "#7e57c2"}},
                    )
                )
                fig_wf.update_layout(
                    title=f"Profit Bridge Waterfall (@{freight_multiplier:.1f}x Freight Rate)",
                    yaxis_title="USD ($)",
                    yaxis_range=[min(0, opt_net * 1.1), total_gp * 1.2],
                    height=360,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_wf, width="stretch")

            pivot_lt = rp_rec_df.pivot(index="Product Name", columns="Region", values="Lead Time Reduction (%)").fillna(0.0)
            pivot_fac = rp_rec_df.pivot(index="Product Name", columns="Region", values="Recommended Factory").fillna("-")
            fig_heat = px.imshow(
                pivot_lt,
                text_auto=".1f",
                color_continuous_scale="Tealgrn",
                aspect="auto",
                title="Lead-Time Improvement Heatmap (%) Across Product × Region Matrix",
                labels=dict(color="LT Reduction (%)"),
                height=470,
            )
            fig_heat.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_heat, width="stretch")
            st.markdown("#### Recommended Factory Blueprint (Product × Region)")
            st.dataframe(pivot_fac, width="stretch")

    # Module 3: Recommendation Dashboard
    with tab3:
        st.subheader("Module 3: Ranked Factory Reallocation Recommendations")
        mode_choice = st.radio(
            "Recommendation Strategy",
            options=[
                "Region × Product Multi-Hub Reallocation (Highest Impact)",
                "Single-Factory Product Consolidation (1 Plant per SKU)",
            ],
            horizontal=True,
        )

        if mode_choice.startswith("Region"):
            rec_show = rp_rec_df[rp_rec_df["Reallocate"]].head(top_n).copy()
            rec_show["Status"] = rec_show.apply(_format_action_badge, axis=1)
            rec_show["Rationale"] = (
                "Cuts haul "
                + rec_show["Curr Dist (km)"].round(0).astype(int).astype(str)
                + "→"
                + rec_show["Rec Dist (km)"].round(0).astype(int).astype(str)
                + " km (-"
                + rec_show["Lead Time Reduction (%)"].round(1).astype(str)
                + "% LT)"
            )
            cols_show = [
                "Status",
                "Region",
                "Product Name",
                "Current Factory",
                "Recommended Factory",
                "Orders",
                "Curr Lead Time (d)",
                "Rec Lead Time (d)",
                "Lead Time Reduction (%)",
                "Freight Savings ($)",
                "Profit Stability (%)",
                "Confidence Score",
                "Composite Score",
                "Rationale",
            ]
        else:
            rec_show = prod_rec_df.head(top_n).copy()
            rec_show["Status"] = rec_show.apply(_format_action_badge, axis=1)
            rec_show["Rationale"] = rec_show["Action"]
            cols_show = [
                "Status",
                "Product Name",
                "Division",
                "Current Factory",
                "Recommended Factory",
                "Orders",
                "Curr Lead Time (d)",
                "Rec Lead Time (d)",
                "Lead Time Reduction (%)",
                "Freight Savings ($)",
                "Profit Stability (%)",
                "Confidence Score",
                "Composite Score",
                "Rationale",
            ]

        if not rec_show.empty:
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Top-N Orders Impacted", f"{int(rec_show['Orders'].sum()):,}")
            s2.metric("Avg Lead-Time Gain", f"{rec_show['Lead Time Reduction (%)'].mean():.1f}%")
            s3.metric("Top-N Freight Savings", f"${rec_show['Freight Savings ($)'].sum():,.2f}")
            s4.metric("Avg Scenario Confidence", f"{rec_show['Confidence Score'].mean():.1f} / 100")

        st.dataframe(rec_show[cols_show], width="stretch", hide_index=True)

        if not rec_show.empty:
            label_col = (
                rec_show["Region"] + " | " + rec_show["Product Name"]
                if "Region" in rec_show.columns
                else rec_show["Product Name"]
            )
            fig_top = px.bar(
                rec_show.assign(Lane=label_col).sort_values("Freight Savings ($)", ascending=True),
                x="Freight Savings ($)",
                y="Lane",
                color="Lead Time Reduction (%)",
                color_continuous_scale="Viridis",
                orientation="h",
                title=f"Expected Freight Savings ($) & Lead-Time Gain (%) - Top {len(rec_show)} Recommendations",
                height=max(360, 28 * len(rec_show) + 120),
            )
            fig_top.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_top, width="stretch")

        csv_bytes = rec_show[cols_show].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Ranked Recommendations (CSV)",
            data=csv_bytes,
            file_name="nassau_candy_recommendations.csv",
            mime="text/csv",
        )

    # Module 4: Risk & Impact Panel
    with tab4:
        st.subheader("Module 4: Risk & Impact Panel - Profit Safety & High-Risk Reassignment Warnings")
        risk_filter = st.pills(
            "Filter by Risk Level (Click to Toggle)",
            options=["High", "Medium", "Low"],
            selection_mode="multi",
            default=["High", "Medium", "Low"],
        )
        risk_view = rp_rec_df[rp_rec_df["Risk Level"].isin(risk_filter)].copy()
        high_risk = rp_rec_df[rp_rec_df["Risk Level"] == "High"]
        med_risk = rp_rec_df[rp_rec_df["Risk Level"] == "Medium"]

        r1, r2, r3 = st.columns(3)
        r1.metric("High-Risk Lanes", len(high_risk), "Thin margin / negative net profit alerts")
        r2.metric("Medium-Risk Lanes", len(med_risk), "Low sample support (n < 15) caution")
        r3.metric("Low-Risk Ready Lanes", int((rp_rec_df["Risk Level"] == "Low").sum()), "High confidence, immediate rollout")

        c_a, c_b = st.columns([1.15, 1.0])
        with c_a:
            fig_risk = px.scatter(
                risk_view,
                x="Lead Time Reduction (%)",
                y="Freight Savings ($)",
                size="Orders",
                color="Risk Level",
                color_discrete_map={"Low": "#26a69a", "Medium": "#ffa726", "High": "#ef5350"},
                hover_data=["Region", "Product Name", "Current Factory", "Recommended Factory", "Confidence Score", "Alerts"],
                title="Operational Gain vs. Financial Impact Quadrant (Sized by Orders)",
                height=410,
            )
            fig_risk.add_hline(y=0, line_dash="dash", line_color="#888888")
            fig_risk.add_vline(x=0, line_dash="dash", line_color="#888888")
            fig_risk.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_risk, width="stretch")

        with c_b:
            sku_risk = (
                work_orders.groupby("Product Name", as_index=False)
                .agg(
                    Orders=("Row ID", "count"),
                    Gross_Profit=("Gross Profit", "sum"),
                    Sales=("Sales", "sum"),
                    Curr_Freight=("curr_freight_adj", "sum"),
                )
            )
            sku_risk["Gross Margin (%)"] = (sku_risk["Gross_Profit"] / sku_risk["Sales"] * 100.0).round(2)
            sku_risk["Baseline Freight / GP (%)"] = (sku_risk["Curr_Freight"] / sku_risk["Gross_Profit"] * 100.0).round(1)
            fig_sku = px.scatter(
                sku_risk,
                x="Gross Margin (%)",
                y="Baseline Freight / GP (%)",
                size="Orders",
                text="Product Name",
                color="Baseline Freight / GP (%)",
                color_continuous_scale="Reds",
                title="SKU Margin Vulnerability (Freight Share of Gross Profit)",
                height=410,
            )
            fig_sku.add_hline(y=100, line_dash="dot", line_color="#ef5350", annotation_text="100% GP Consumed by Freight")
            fig_sku.update_traces(textposition="top center", textfont_size=9)
            fig_sku.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_sku, width="stretch")

        st.markdown("#### Active Profit Impact Alerts & Mitigation Playbooks")
        if high_risk.empty and med_risk.empty:
            st.success("No High or Medium risk alerts triggered for the current filter selection.")
        else:
            a_col1, a_col2 = st.columns(2)
            with a_col1:
                for _, row in high_risk.head(6).iterrows():
                    margin_pct = row["Gross Profit ($)"] / max(row["Sales ($)"], 1.0) * 100.0
                    st.markdown(
                        f"""
                        <div class="alert-box-high">
                            <strong>HIGH RISK - {row['Region']} | {row['Product Name']}</strong> (n={row['Orders']}, Margin={margin_pct:.1f}%)<br/>
                            <small>{row['Alerts']} | <em>Playbook: Restrict expedited air tiers & fulfill locally within &lt;1,000 km.</em></small>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            with a_col2:
                for _, row in med_risk.head(6).iterrows():
                    st.markdown(
                        f"""
                        <div class="alert-box-med">
                            <strong>MEDIUM RISK - {row['Region']} | {row['Product Name']}</strong> (n={row['Orders']}, Conf={row['Confidence Score']:.1f})<br/>
                            <small>{row['Alerts']} | <em>Playbook: Run 90-day pilot before reallocating factory tooling.</em></small>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        st.dataframe(
            risk_view[
                [
                    "Region",
                    "Product Name",
                    "Current Factory",
                    "Recommended Factory",
                    "Orders",
                    "Gross Profit ($)",
                    "Freight Savings ($)",
                    "Profit Stability (%)",
                    "Confidence Score",
                    "Risk Level",
                    "Alerts",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

    # Module 5: ML Models, Live Predictor & Route Clusters
    with tab5:
        st.subheader("Predictive Modeling Benchmark, Instant Live Predictor & Route Clustering")

        with st.container(border=True):
            st.markdown("#### Instant Live Lead-Time Predictor (All 3 Trained Models)")
            p1, p2, p3, p4, p5 = st.columns(5)
            with p1:
                lp_prod = st.selectbox("Product", options=all_products, index=all_products.index(selected_product), key="lp_p")
            with p2:
                lp_fac = st.selectbox("Origin Factory", options=list(FACTORIES.keys()), key="lp_f")
            with p3:
                lp_reg = st.selectbox("Destination Region", options=all_regions, key="lp_r")
            with p4:
                reg_states = sorted(df[df["Region"] == lp_reg]["State/Province"].unique().tolist())
                lp_state = st.selectbox("State/Province", options=reg_states, key="lp_s")
            with p5:
                lp_mode = st.selectbox("Ship Mode", options=SHIP_MODES, index=3, key="lp_m")

            match = pred_lookup[
                (pred_lookup["Product Name"] == lp_prod)
                & (pred_lookup["Origin Factory"] == lp_fac)
                & (pred_lookup["State/Province"] == lp_state)
                & (pred_lookup["Ship Mode"] == lp_mode)
            ]
            if not match.empty:
                m_row = match.iloc[0]
                pm1, pm2, pm3, pm4 = st.columns(4)
                pm1.metric("Route Distance", f"{m_row['distance_km']:,.1f} km", f"{lp_fac} → {lp_state}")
                pm2.metric("Random Forest (Best)", f"{m_row['pred_random_forest_regressor']:.2f} days", f"CV R² = {model_comp.iloc[0]['cv_r2_mean']:.3f}")
                pm3.metric("Gradient Boosting", f"{m_row['pred_gradient_boosting_regressor']:.2f} days", f"CV R² = {model_comp.iloc[1]['cv_r2_mean']:.3f}")
                pm4.metric("Linear Regression (Base)", f"{m_row['pred_linear_regression']:.2f} days", f"CV R² = {model_comp.iloc[2]['cv_r2_mean']:.3f}")

        mc1, mc2 = st.columns([1.0, 1.05])
        with mc1:
            mc_melt = model_comp.melt(
                id_vars="model",
                value_vars=["test_rmse", "test_mae", "test_r2"],
                var_name="Metric",
                value_name="Score",
            )
            mc_melt["Metric"] = mc_melt["Metric"].map(
                {"test_rmse": "Holdout RMSE (d)", "test_mae": "Holdout MAE (d)", "test_r2": "Holdout R²"}
            )
            fig_mc = px.bar(
                mc_melt,
                x="Metric",
                y="Score",
                color="model",
                barmode="group",
                text=mc_melt["Score"].round(3),
                title="Regression Benchmark: RMSE, MAE & R² (20% Holdout)",
                height=350,
            )
            fig_mc.update_traces(textposition="outside")
            fig_mc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_mc, width="stretch")
            st.dataframe(model_comp, width="stretch", hide_index=True)

        with mc2:
            best_fi = pd.DataFrame(model_sum["feature_importances"][model_sum["best_model"]]).head(10)
            best_fi["feature"] = best_fi["feature"].str.replace("cat__", "").str.replace("num__", "")
            fig_fi = px.bar(
                best_fi.sort_values("importance", ascending=True),
                x="importance",
                y="feature",
                orientation="h",
                title=f"Top 10 Feature Importances - {model_sum['best_model']}",
                color="importance",
                color_continuous_scale="Purples",
                height=340,
            )
            fig_fi.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_fi, width="stretch")

            resid = test_preds["actual_lead_time"] - test_preds["pred_random_forest_regressor"]
            fig_res = px.histogram(
                pd.DataFrame({"Prediction Error (Actual - Predicted Days)": resid}),
                x="Prediction Error (Actual - Predicted Days)",
                nbins=24,
                color_discrete_sequence=["#7e57c2"],
                title="Holdout Test Residual Error Distribution (Random Forest)",
                height=260,
            )
            fig_res.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_res, width="stretch")

        st.markdown("#### K-Means Route Performance Clustering (Filtered by Region)")
        rc_filt = route_clusters[route_clusters["Region"].isin(selected_regions)].copy()
        rp_cl_filt = rp_clusters[rp_clusters["Region"].isin(selected_regions)].copy()

        fig_cl = px.scatter(
            rc_filt,
            x="avg_distance_km",
            y="avg_lead_time",
            size="order_count",
            color="cluster_name",
            hover_name="route_label",
            hover_data=["Region", "avg_excess_distance_km", "slow_order_pct", "avg_margin_pct"],
            title="Factory → State Route Clusters (k = 4, Silhouette = 0.324)",
            height=390,
        )
        fig_cl.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_cl, width="stretch")

        cl_l, cl_r = st.columns(2)
        with cl_l:
            slow_routes = rc_filt.sort_values(["avg_lead_time", "slow_order_pct"], ascending=False).head(10)
            fig_slow = px.bar(
                slow_routes.sort_values("avg_lead_time", ascending=True),
                x="avg_lead_time",
                y="route_label",
                color="slow_order_pct",
                color_continuous_scale="OrRd",
                orientation="h",
                title="Top 10 Consistently Slow Routes (Avg Lead Time & Slow %)",
                height=360,
            )
            fig_slow.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_slow, width="stretch")
            st.dataframe(
                slow_routes[["route_label", "Region", "order_count", "avg_lead_time", "slow_order_pct", "avg_distance_km"]],
                width="stretch",
                hide_index=True,
            )
        with cl_r:
            congested = rp_cl_filt.sort_values("congestion_score", ascending=False).head(10).copy()
            congested["Lane"] = congested["Region"] + " | " + congested["Product Name"]
            fig_cong = px.bar(
                congested.sort_values("congestion_score", ascending=True),
                x="congestion_score",
                y="Lane",
                color="avg_excess_distance_km",
                color_continuous_scale="YlOrBr",
                orientation="h",
                title="Top 10 Congested Region × Product Combinations (Score /100)",
                height=360,
            )
            fig_cong.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_cong, width="stretch")
            st.dataframe(
                congested[["Region", "Product Name", "Origin Factory", "order_count", "avg_distance_km", "congestion_score"]],
                width="stretch",
                hide_index=True,
            )

    st.divider()
    st.caption(
        "Project by Undi Chandra Harsha | Data Analyst Intern (E-Commerce Domain, Started Oct 10, 2026) | Unified Mentor Internship"
    )


if __name__ == "__main__":
    main()
