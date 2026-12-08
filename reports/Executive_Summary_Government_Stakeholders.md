# Executive Summary for Government & Public-Sector Stakeholders: Regional Freight Efficiency & Supply-Chain Utilization

**Author:** Undi Chandra Harsha  
**Role:** Data Analyst Intern (E-Commerce Analytics)  
**Internship Start Date:** October 10, 2026  
**Partner Reference:** [Nassau Candy Distributor](https://www.nassaucandy.com/)  

---

## 1. Purpose

Public-sector transportation, commerce, and regional economic agencies share an interest in reducing avoidable interstate freight mileage and balancing regional manufacturing activity. When wholesale e-commerce suppliers tie products to single plants regardless of customer location, trucks haul goods across the country unnecessarily, worsening highway congestion, raising emissions, and leaving central plants underused.

This summary outlines the operational and regional infrastructure findings from analyzing 10,192 validated North American orders across Nassau Candy Distributor's five U.S. factories (`Casa Grande, AZ`; `Savannah, GA`; `Thief River Falls, MN`; `Rock Island, IL`; and `Memphis, TN`).

---

## 2. Key Baseline Findings

Geocoding `654` U.S. ZIP codes and Canadian postal zones across `10,192` clean shipments revealed three structural inefficiencies:

1. **Avoidable Interstate Freight Miles:** About `68.34%` of orders ship from a factory farther away than the nearest available plant. Average shipping distance is **`2,008.5 km`** versus an achievable nearest-factory baseline of **`818.36 km`**, leaving **`1,190.14 km` of excess haul per order**.
2. **Uneven Regional Manufacturing Load:** Two coastal/border plants (*Lot's O' Nuts* in Arizona at `55.8%` and *Wicked Choccy's* in Georgia at `40.7%`) handle **`96.6%` of all orders**, while heartland plants in **Rock Island, IL** (`2.1%`), **Memphis, TN** (`1.0%`), and **Thief River Falls, MN** (`0.3%`) remain underutilized.
3. **Slow Long-Haul Corridors:** K-Means route clustering (`k = 4`, Silhouette `= 0.3235`) identified **`44` high-excess-distance corridors** (`4,545` orders averaging `2,839 km`) and **`10` slow routes** (`4.80` days avg, `71.4%` slow-delivery rate), concentrated on cross-country *Georgia <-> Pacific* and *Arizona <-> Atlantic/Gulf* lanes.

---

## 3. Projected Impact of Multi-Hub Reallocation

Using a validated **Random Forest Regressor** (`5-fold CV R² = 0.6870`, `MAE = 0.807 days`) with a balanced `50%` speed / `50%` profit simulation engine, reallocating production across the five existing plants yields measurable public and commercial benefits without new factory construction:

| Indicator | Baseline Static Network | Optimized Multi-Hub Network | Net Change |
| :--- | :---: | :---: | :---: |
| **Average Haul Distance** | `2,008.5 km` | `915.1 km` | **-54.44% (-1,093.4 km/order)** |
| **Average Delivery Lead Time** | `3.961 days` | `3.313 days` | **-16.36% faster delivery** |
| **Estimated Freight Spend** | `$36,322.79` | `$16,430.29` | **-$19,892.50 (-54.8% freight cost)** |
| **Net Profit (After Freight)** | `$57,080.01` | `$76,972.51` | **+34.85% (100.0% Profit Stability)** |
| **Scenario Reliability & Coverage** | - | **87.8 / 100 Confidence** | `63.42%` orders (`43/53` lanes) |

---

## 4. Policy and Operational Recommendations

1. **Regional Co-Production for High-Volume Chocolate Lanes:** Producing top Wonka chocolate bars closer to regional demand (Pacific via Arizona; Atlantic and Gulf via Georgia; Interior via Illinois and Tennessee) removes over `1,093 km` per order and lowers cold-chain spoilage risk.
2. **Increase Utilization of Midwest and Mid-South Facilities:** Routing `2,335` Interior orders through **Rock Island, IL** and **Memphis, TN** cuts regional transit distances from `~1,900 km` to `~750-815 km`, supporting local industrial jobs and freight efficiency.
3. **Protect Low-Margin Products:** Automated risk checks flag thin-margin items like *Kazookles* (`7.69%` margin) and low-price *Wonka Gum* (`$1.25/unit`) so they stay on low-cost regional ground routes rather than costly expedited air tiers.
4. **Transparent Decision Tracking:** The accompanying Streamlit dashboard (`app.py`) lets operations teams test speed-versus-profit priorities and verify financial safety before executing any route change.
