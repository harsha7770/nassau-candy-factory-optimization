"""Scenario Simulation Engine, Multi-Objective Optimization Logic, and KPI Engine
for Nassau Candy Distributor Factory Reallocation.
Vectorized 5-factory batch inference ensures sub-second response in Streamlit.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    FACTORIES,
    FEATURE_COLS,
    FREIGHT_COST_PER_UNIT_1000KM,
    PROCESSED_DIR,
    slugify_factory,
)

# Linehaul transit-time elasticity (days per 1,000 km) calibrated by carrier service tier
TRANSIT_DAYS_PER_1000KM: Dict[str, float] = {
    "Same Day": 0.05,
    "First Class": 0.25,
    "Second Class": 0.50,
    "Standard Class": 0.75,
}


def load_simulation_assets() -> Tuple[pd.DataFrame, object]:
    """Load cleaned shipment records and the trained best lead-time model."""
    import joblib

    df = pd.read_csv(PROCESSED_DIR / "cleaned_shipments.csv")
    model = joblib.load(ARTIFACTS_DIR / "best_lead_time_model.joblib")
    return df, model


def precompute_factory_counterfactuals(df: pd.DataFrame, model: object) -> pd.DataFrame:
    """Run batch ML + physical transit counterfactuals across all 5 factories once."""
    out = df[
        [
            "Row ID",
            "Region",
            "Division",
            "Product Name",
            "Origin Factory",
            "Ship Mode",
            "Units",
            "Sales",
            "Gross Profit",
            "gross_margin_pct",
            "distance_km",
        ]
    ].copy()

    # Ensure single-threaded inference in interactive web session to avoid threadpool overhead
    if hasattr(model, "named_steps") and "regressor" in model.named_steps:
        reg = model.named_steps["regressor"]
        if hasattr(reg, "n_jobs"):
            reg.n_jobs = 1

    X_base = df[FEATURE_COLS].copy()
    ml_curr = model.predict(X_base)
    curr_dist = df["distance_km"].to_numpy(dtype=float)
    transit_sens = df["Ship Mode"].map(TRANSIT_DAYS_PER_1000KM).to_numpy(dtype=float)
    freight_rates = df["Ship Mode"].map(FREIGHT_COST_PER_UNIT_1000KM).to_numpy(dtype=float)
    units = df["Units"].to_numpy(dtype=float)
    gp = df["Gross Profit"].to_numpy(dtype=float)

    out["ml_curr_lt"] = ml_curr
    out["curr_freight_usd"] = units * (curr_dist / 1000.0) * freight_rates
    out["curr_net_profit_usd"] = gp - out["curr_freight_usd"]

    for fname in FACTORIES:
        slug = slugify_factory(fname)
        dist_col = f"dist_{slug}_km"
        alt_dist = df[dist_col].to_numpy(dtype=float)

        X_alt = X_base.copy()
        X_alt["Origin Factory"] = fname
        X_alt["distance_km"] = alt_dist
        ml_alt = model.predict(X_alt)
        transit_delta = ((alt_dist - curr_dist) / 1000.0) * transit_sens
        sim_lt = np.clip(ml_alt + transit_delta, 0.0, 8.0)

        alt_freight = units * (alt_dist / 1000.0) * freight_rates
        out[f"dist_{slug}_km"] = alt_dist
        out[f"ml_lt_{slug}"] = ml_alt
        out[f"sim_lt_{slug}"] = sim_lt
        out[f"freight_{slug}_usd"] = alt_freight
        out[f"net_profit_{slug}_usd"] = gp - alt_freight

    return out


def _score_slice_from_precomputed(
    slice_df: pd.DataFrame,
    speed_weight: float = 0.50,
    freight_multiplier: float = 1.0,
) -> pd.DataFrame:
    """Aggregate precomputed counterfactual rows for any slice across all 5 factories."""
    if slice_df.empty:
        return pd.DataFrame()

    speed_weight = float(np.clip(speed_weight, 0.0, 1.0))
    profit_weight = 1.0 - speed_weight
    freight_multiplier = float(np.clip(freight_multiplier, 0.25, 3.0))

    n_orders = len(slice_df)
    total_sales = float(slice_df["Sales"].sum())
    total_gp = float(slice_df["Gross Profit"].sum())
    avg_margin_pct = float(slice_df["gross_margin_pct"].mean())

    ml_curr = slice_df["ml_curr_lt"].to_numpy(dtype=float)
    curr_dist = slice_df["distance_km"].to_numpy(dtype=float)
    gp_arr = slice_df["Gross Profit"].to_numpy(dtype=float)
    curr_freight = slice_df["curr_freight_usd"].to_numpy(dtype=float) * freight_multiplier
    curr_net_profit = gp_arr - curr_freight

    curr_mean_lt = float(ml_curr.mean())
    curr_mean_dist = float(curr_dist.mean())
    curr_total_freight = float(curr_freight.sum())
    curr_total_net_profit = float(curr_net_profit.sum())
    curr_slow_share = float((ml_curr >= 4.5).mean() * 100.0)
    curr_longhaul_share = float((curr_dist > 2500.0).mean() * 100.0)

    rows: List[Dict] = []
    for fname, fmeta in FACTORIES.items():
        slug = slugify_factory(fname)
        alt_dist = slice_df[f"dist_{slug}_km"].to_numpy(dtype=float)
        ml_alt = slice_df[f"ml_lt_{slug}"].to_numpy(dtype=float)
        sim_lt = slice_df[f"sim_lt_{slug}"].to_numpy(dtype=float)
        alt_freight = slice_df[f"freight_{slug}_usd"].to_numpy(dtype=float) * freight_multiplier
        alt_net_profit = gp_arr - alt_freight

        alt_mean_lt = float(sim_lt.mean())
        alt_mean_dist = float(alt_dist.mean())
        alt_total_freight = float(alt_freight.sum())
        alt_total_net_profit = float(alt_net_profit.sum())

        lt_reduction_days = curr_mean_lt - alt_mean_lt
        lt_reduction_pct = (lt_reduction_days / max(curr_mean_lt, 0.50)) * 100.0
        dist_reduction_km = curr_mean_dist - alt_mean_dist
        dist_reduction_pct = (dist_reduction_km / max(curr_mean_dist, 1e-6)) * 100.0

        freight_savings_usd = curr_total_freight - alt_total_freight
        net_profit_delta_usd = alt_total_net_profit - curr_total_net_profit
        net_profit_change_pct = (net_profit_delta_usd / max(abs(curr_total_net_profit), 1e-6)) * 100.0
        profit_impact_stability = float(np.clip(100.0 - max(0.0, -net_profit_change_pct), 0.0, 100.0))

        alt_slow_share = float((sim_lt >= 4.5).mean() * 100.0)
        alt_longhaul_share = float((alt_dist > 2500.0).mean() * 100.0)
        risk_reduction_pct = (
            0.5 * (curr_slow_share - alt_slow_share) + 0.5 * (curr_longhaul_share - alt_longhaul_share)
        )

        sample_factor = 1.0 - float(np.exp(-n_orders / 30.0))
        closer_consistency = float((alt_dist <= curr_dist).mean())
        confidence_score = (0.45 * sample_factor + 0.35 * 0.6803 + 0.20 * closer_consistency) * 100.0

        alerts: List[str] = []
        if avg_margin_pct < 20.0:
            alerts.append("Thin Margin (<20%): Vulnerable to freight spikes")
        if alt_total_net_profit < 0:
            alerts.append("Negative Net Profit under simulated freight")
        elif net_profit_delta_usd < -0.05 * max(curr_total_net_profit, 1.0):
            alerts.append("Profit Erosion Alert (>5% net profit drop)")
        if alt_mean_dist > curr_mean_dist + 50.0:
            alerts.append("Distance Penalty: Longer haul than baseline")
        if n_orders < 15:
            alerts.append(f"Low Sample Size (n={n_orders}): Lower statistical confidence")

        risk_level = (
            "High"
            if any(k in " ".join(alerts) for k in ["Negative", "Profit Erosion", "Thin Margin"])
            else ("Medium" if alerts else "Low")
        )

        rows.append(
            {
                "candidate_factory": fname,
                "factory_hub": fmeta["city"],
                "n_orders": n_orders,
                "total_sales_usd": round(total_sales, 2),
                "total_gross_profit_usd": round(total_gp, 2),
                "curr_lead_time_days": round(curr_mean_lt, 3),
                "ml_only_pred_days": round(float(ml_alt.mean()), 3),
                "sim_lead_time_days": round(alt_mean_lt, 3),
                "lead_time_reduction_days": round(lt_reduction_days, 3),
                "lead_time_reduction_pct": round(lt_reduction_pct, 2),
                "curr_distance_km": round(curr_mean_dist, 1),
                "sim_distance_km": round(alt_mean_dist, 1),
                "distance_reduction_km": round(dist_reduction_km, 1),
                "distance_reduction_pct": round(dist_reduction_pct, 2),
                "curr_freight_usd": round(curr_total_freight, 2),
                "sim_freight_usd": round(alt_total_freight, 2),
                "freight_savings_usd": round(freight_savings_usd, 2),
                "curr_net_profit_usd": round(curr_total_net_profit, 2),
                "sim_net_profit_usd": round(alt_total_net_profit, 2),
                "net_profit_delta_usd": round(net_profit_delta_usd, 2),
                "net_profit_change_pct": round(net_profit_change_pct, 2),
                "profit_impact_stability": round(profit_impact_stability, 2),
                "risk_reduction_pct": round(risk_reduction_pct, 2),
                "confidence_score": round(confidence_score, 1),
                "risk_level": risk_level,
                "alerts": " | ".join(alerts) if alerts else "None",
            }
        )

    res = pd.DataFrame(rows)

    def _minmax(s: pd.Series) -> pd.Series:
        span = s.max() - s.min()
        if span < 1e-9:
            return pd.Series(np.full(len(s), 0.5), index=s.index)
        return (s - s.min()) / span

    norm_lt = _minmax(res["lead_time_reduction_pct"])
    norm_risk = _minmax(res["risk_reduction_pct"])
    norm_profit = _minmax(res["net_profit_change_pct"])

    res["composite_score"] = np.round(
        (speed_weight * (0.70 * norm_lt + 0.30 * norm_risk) + profit_weight * norm_profit) * 100.0,
        2,
    )
    res = res.sort_values("composite_score", ascending=False).reset_index(drop=True)
    res["rank"] = np.arange(1, len(res) + 1)
    return res


def simulate_factory_candidates(
    df_slice: pd.DataFrame,
    model: object | None = None,
    speed_weight: float = 0.50,
    precomputed_df: pd.DataFrame | None = None,
    freight_multiplier: float = 1.0,
) -> pd.DataFrame:
    """Simulate assigning all orders in `df_slice` to each of the 5 factories."""
    if df_slice.empty:
        return pd.DataFrame()
    if precomputed_df is not None:
        sub = precomputed_df[precomputed_df["Row ID"].isin(df_slice["Row ID"])]
        return _score_slice_from_precomputed(
            sub, speed_weight=speed_weight, freight_multiplier=freight_multiplier
        )
    pre = precompute_factory_counterfactuals(df_slice, model)
    return _score_slice_from_precomputed(
        pre, speed_weight=speed_weight, freight_multiplier=freight_multiplier
    )


def generate_network_recommendations(
    df: pd.DataFrame,
    model: object | None = None,
    speed_weight: float = 0.50,
    ship_mode_filter: Optional[List[str]] = None,
    region_filter: Optional[List[str]] = None,
    precomputed_df: pd.DataFrame | None = None,
    freight_multiplier: float = 1.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Generate Product-level and Region x Product reallocation recommendations plus network KPIs."""
    if precomputed_df is None:
        precomputed_df = precompute_factory_counterfactuals(df, model)

    work_df = precomputed_df.copy()
    if ship_mode_filter:
        work_df = work_df[work_df["Ship Mode"].isin(ship_mode_filter)]
    if region_filter:
        work_df = work_df[work_df["Region"].isin(region_filter)]

    total_network_orders = len(work_df)

    # 1. Product-level recommendations
    prod_recs: List[Dict] = []
    for product, grp in work_df.groupby("Product Name"):
        curr_factory = grp["Origin Factory"].iloc[0]
        division = grp["Division"].iloc[0]
        sim_df = _score_slice_from_precomputed(
            grp, speed_weight=speed_weight, freight_multiplier=freight_multiplier
        )
        best = sim_df.iloc[0]
        curr_row = sim_df[sim_df["candidate_factory"] == curr_factory].iloc[0]
        should_reassign = (
            best["candidate_factory"] != curr_factory
            and best["lead_time_reduction_pct"] > 0.5
            and best["net_profit_delta_usd"] >= 0.0
        )
        chosen = best if should_reassign else curr_row
        action = f"Reassign to {best['candidate_factory']}" if should_reassign else f"Retain at {curr_factory}"
        prod_recs.append(
            {
                "Product Name": product,
                "Division": division,
                "Current Factory": curr_factory,
                "Recommended Factory": chosen["candidate_factory"],
                "Action": action,
                "Orders": int(chosen["n_orders"]),
                "Curr Lead Time (d)": curr_row["sim_lead_time_days"],
                "Rec Lead Time (d)": chosen["sim_lead_time_days"],
                "Lead Time Reduction (%)": chosen["lead_time_reduction_pct"],
                "Curr Dist (km)": curr_row["sim_distance_km"],
                "Rec Dist (km)": chosen["sim_distance_km"],
                "Dist Reduction (%)": chosen["distance_reduction_pct"],
                "Freight Savings ($)": chosen["freight_savings_usd"],
                "Net Profit Delta ($)": chosen["net_profit_delta_usd"],
                "Profit Stability (%)": chosen["profit_impact_stability"],
                "Risk Reduction (%)": chosen["risk_reduction_pct"],
                "Confidence Score": chosen["confidence_score"],
                "Composite Score": chosen["composite_score"],
                "Risk Level": chosen["risk_level"],
                "Alerts": chosen["alerts"],
            }
        )
    prod_rec_df = pd.DataFrame(prod_recs).sort_values("Composite Score", ascending=False).reset_index(drop=True)

    # 2. Region x Product multi-hub reallocation recommendations
    rp_recs: List[Dict] = []
    for (region, product), grp in work_df.groupby(["Region", "Product Name"]):
        curr_factory = grp["Origin Factory"].iloc[0]
        division = grp["Division"].iloc[0]
        sim_df = _score_slice_from_precomputed(
            grp, speed_weight=speed_weight, freight_multiplier=freight_multiplier
        )
        best = sim_df.iloc[0]
        curr_row = sim_df[sim_df["candidate_factory"] == curr_factory].iloc[0]
        reallocate = (
            best["candidate_factory"] != curr_factory
            and best["net_profit_delta_usd"] >= 0.0
            and (best["lead_time_reduction_pct"] > 0.5 or best["freight_savings_usd"] > 0.0)
        )
        chosen = best if reallocate else curr_row
        rp_recs.append(
            {
                "Region": region,
                "Product Name": product,
                "Division": division,
                "Current Factory": curr_factory,
                "Recommended Factory": chosen["candidate_factory"],
                "Reallocate": reallocate,
                "Orders": int(chosen["n_orders"]),
                "Units": int(grp["Units"].sum()),
                "Sales ($)": round(float(grp["Sales"].sum()), 2),
                "Gross Profit ($)": round(float(grp["Gross Profit"].sum()), 2),
                "Curr Lead Time (d)": curr_row["sim_lead_time_days"],
                "Rec Lead Time (d)": chosen["sim_lead_time_days"],
                "Lead Time Reduction (%)": chosen["lead_time_reduction_pct"],
                "Curr Dist (km)": curr_row["sim_distance_km"],
                "Rec Dist (km)": chosen["sim_distance_km"],
                "Dist Reduction (%)": chosen["distance_reduction_pct"],
                "Freight Savings ($)": chosen["freight_savings_usd"],
                "Net Profit Delta ($)": chosen["net_profit_delta_usd"],
                "Profit Stability (%)": chosen["profit_impact_stability"],
                "Risk Reduction (%)": chosen["risk_reduction_pct"],
                "Confidence Score": chosen["confidence_score"],
                "Composite Score": chosen["composite_score"],
                "Risk Level": chosen["risk_level"],
                "Alerts": chosen["alerts"],
            }
        )
    rp_rec_df = pd.DataFrame(rp_recs).sort_values(
        ["Freight Savings ($)", "Lead Time Reduction (%)"], ascending=False
    ).reset_index(drop=True)

    if not rp_rec_df.empty and total_network_orders > 0:
        w = rp_rec_df["Orders"].to_numpy(dtype=float)
        curr_lt_w = float(np.average(rp_rec_df["Curr Lead Time (d)"], weights=w))
        rec_lt_w = float(np.average(rp_rec_df["Rec Lead Time (d)"], weights=w))
        lt_red_pct = (curr_lt_w - rec_lt_w) / max(curr_lt_w, 0.50) * 100.0
        curr_dist_w = float(np.average(rp_rec_df["Curr Dist (km)"], weights=w))
        rec_dist_w = float(np.average(rp_rec_df["Rec Dist (km)"], weights=w))
        dist_red_pct = (curr_dist_w - rec_dist_w) / max(curr_dist_w, 1e-6) * 100.0

        total_freight_savings = float(rp_rec_df["Freight Savings ($)"].sum())
        total_gp = float(rp_rec_df["Gross Profit ($)"].sum())
        f_mult = float(np.clip(freight_multiplier, 0.25, 3.0))
        curr_freight = float(work_df["curr_freight_usd"].sum()) * f_mult
        curr_net = total_gp - curr_freight
        rec_net = curr_net + total_freight_savings
        profit_stability = float(
            np.clip(100.0 - max(0.0, -(total_freight_savings / max(abs(curr_net), 1e-6)) * 100.0), 0.0, 100.0)
        )
        net_profit_uplift_pct = (total_freight_savings / max(abs(curr_net), 1e-6)) * 100.0

        actionable = rp_rec_df[rp_rec_df["Reallocate"]]
        coverage_pct = float(actionable["Orders"].sum() / total_network_orders * 100.0)
        avg_conf = float(np.average(rp_rec_df["Confidence Score"], weights=w))

        kpis = {
            "total_orders_evaluated": int(total_network_orders),
            "baseline_avg_lead_time_days": round(curr_lt_w, 3),
            "recommended_avg_lead_time_days": round(rec_lt_w, 3),
            "lead_time_reduction_pct": round(lt_red_pct, 2),
            "baseline_avg_distance_km": round(curr_dist_w, 1),
            "recommended_avg_distance_km": round(rec_dist_w, 1),
            "distance_reduction_pct": round(dist_red_pct, 2),
            "total_freight_savings_usd": round(total_freight_savings, 2),
            "baseline_net_profit_usd": round(curr_net, 2),
            "recommended_net_profit_usd": round(rec_net, 2),
            "net_profit_uplift_pct": round(net_profit_uplift_pct, 2),
            "profit_impact_stability_pct": round(profit_stability, 2),
            "scenario_confidence_score": round(avg_conf, 1),
            "recommendation_coverage_pct": round(coverage_pct, 2),
            "n_reallocated_lanes": int(len(actionable)),
            "n_total_lanes": int(len(rp_rec_df)),
        }
    else:
        kpis = {}

    return prod_rec_df, rp_rec_df, kpis


def build_before_after_summary(
    precomputed_df: pd.DataFrame,
    rp_rec_df: pd.DataFrame,
    ship_mode_filter: Optional[List[str]] = None,
    region_filter: Optional[List[str]] = None,
    freight_multiplier: float = 1.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build order-level before/after arrays, ship-mode breakdown, and factory workload balance."""
    work = precomputed_df.copy()
    if ship_mode_filter:
        work = work[work["Ship Mode"].isin(ship_mode_filter)]
    if region_filter:
        work = work[work["Region"].isin(region_filter)]

    if work.empty or rp_rec_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    lane_map = rp_rec_df.set_index(["Region", "Product Name"])["Recommended Factory"].to_dict()
    f_mult = float(np.clip(freight_multiplier, 0.25, 3.0))

    rec_fac = [
        lane_map.get((r, p), orig)
        for r, p, orig in zip(work["Region"], work["Product Name"], work["Origin Factory"])
    ]
    work["Recommended Factory"] = rec_fac

    rec_lt = np.empty(len(work), dtype=float)
    rec_dist = np.empty(len(work), dtype=float)
    rec_freight = np.empty(len(work), dtype=float)
    for fname in FACTORIES:
        mask = work["Recommended Factory"].to_numpy() == fname
        if mask.any():
            slug = slugify_factory(fname)
            rec_lt[mask] = work.loc[mask, f"sim_lt_{slug}"].to_numpy(dtype=float)
            rec_dist[mask] = work.loc[mask, f"dist_{slug}_km"].to_numpy(dtype=float)
            rec_freight[mask] = work.loc[mask, f"freight_{slug}_usd"].to_numpy(dtype=float) * f_mult

    work["sim_rec_lt"] = rec_lt
    work["sim_rec_dist"] = rec_dist
    work["sim_rec_freight"] = rec_freight
    work["curr_freight_adj"] = work["curr_freight_usd"] * f_mult

    mode_summary = (
        work.groupby("Ship Mode", as_index=False)
        .agg(
            Orders=("Row ID", "count"),
            Baseline_LT=("ml_curr_lt", "mean"),
            Recommended_LT=("sim_rec_lt", "mean"),
            Baseline_Dist=("distance_km", "mean"),
            Recommended_Dist=("sim_rec_dist", "mean"),
            Freight_Savings=("curr_freight_adj", lambda s: float(s.sum())),
            Rec_Freight=("sim_rec_freight", "sum"),
        )
    )
    mode_summary["Freight_Savings"] = (mode_summary["Freight_Savings"] - mode_summary["Rec_Freight"]).round(2)
    mode_summary["LT_Reduction_Pct"] = (
        (mode_summary["Baseline_LT"] - mode_summary["Recommended_LT"])
        / np.maximum(mode_summary["Baseline_LT"], 0.50)
        * 100.0
    ).round(2)

    fac_before = (
        work.groupby("Origin Factory", as_index=False)
        .agg(Orders=("Row ID", "count"), Units=("Units", "sum"))
        .rename(columns={"Origin Factory": "Factory"})
        .assign(Scenario="Current Baseline")
    )
    fac_after = (
        work.groupby("Recommended Factory", as_index=False)
        .agg(Orders=("Row ID", "count"), Units=("Units", "sum"))
        .rename(columns={"Recommended Factory": "Factory"})
        .assign(Scenario="Recommended Multi-Hub")
    )
    workload_df = pd.concat([fac_before, fac_after], ignore_index=True)

    return work, mode_summary, workload_df


if __name__ == "__main__":
    df_clean, model = load_simulation_assets()
    pre_df = precompute_factory_counterfactuals(df_clean, model)
    pre_df.to_parquet(ARTIFACTS_DIR / "precomputed_counterfactuals.parquet", index=False)
    prod_df, rp_df, kpi_dict = generate_network_recommendations(
        df_clean, model, speed_weight=0.50, precomputed_df=pre_df
    )
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    prod_df.to_csv(ARTIFACTS_DIR / "product_recommendations.csv", index=False)
    rp_df.to_csv(ARTIFACTS_DIR / "region_product_recommendations.csv", index=False)
    with open(ARTIFACTS_DIR / "optimization_kpis.json", "w", encoding="utf-8") as f:
        json.dump(kpi_dict, f, indent=2)

    print("Precomputed counterfactuals saved:", pre_df.shape)
    print("KPIs:", json.dumps(kpi_dict, indent=2))
