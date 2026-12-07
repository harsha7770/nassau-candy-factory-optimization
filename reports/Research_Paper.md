# Factory Reallocation & Shipping Optimization for Nassau Candy Distributor

**Author:** Undi Chandra Harsha  
**Role:** Data Analyst Intern (E-Commerce & Supply Chain Domain)  
**Internship Start Date:** October 10, 2026  
**Company Reference:** [Nassau Candy Distributor](https://www.nassaucandy.com/)  

---

## Abstract

In e-commerce and wholesale confectionery distribution, shipping speed and freight efficiency directly shape customer retention and unit profitability. Under Nassau Candy Distributor's current fulfillment setup, every product is locked to one manufacturing plant regardless of the buyer's location. Analyzing 10,194 historical orders across the United States and Canada shows that **68.34% of shipments do not originate from the closest factory**, adding an average of **1,190.14 km of extra transit distance per order** (`2,008.5 km` actual vs. `818.36 km` nearest-factory baseline). Estimated linehaul freight consumes **38.9% of gross profit** (`$36,322.79` out of `$93,402.80`). To evaluate alternatives before making operational changes, this study builds a predictive modeling and scenario simulation system using Python and scikit-learn. After fixing a deterministic date-shift artifact in the raw data and geocoding 654 postal zones, three regression models are benchmarked, with **Random Forest Regressor** performing best (`Holdout RMSE = 0.9919 days`, `MAE = 0.8070 days`, `5-fold CV R² = 0.6870`). K-Means clustering (`k = 4`, Silhouette `= 0.3235`) isolates 44 high-excess-distance routes and 10 slow long-haul routes. Finally, counterfactual simulation shows that shifting to regional multi-hub allocation across the existing five plants lowers average lead time by **16.36%** (`3.961` to `3.313` days), cuts shipping distance by **54.44%**, and saves **$19,892.50** in freight (**+34.85%** net profit uplift) with **100.0% profit stability**.

---

## 1. Background and Problem Statement

Nassau Candy Distributor began in Hempstead, New York in the early 1900s and expanded into national wholesale distribution and manufacturing from its Hicksville, NY headquarters during the 1980s. Today, the company supplies over 25,000 products and operates six regional distribution hubs (New York, Michigan, Florida, Texas, and two in California), using refrigerated trucks and cold-pack insulation to protect temperature-sensitive chocolates during transit.

In the operational dataset examined here, 15 products across three divisions (`Chocolate`, `Sugar`, and `Other`) are assigned to five factories:

- **Lot's O' Nuts** (`32.8819, -111.7680`, Casa Grande, AZ): *Wonka Bar - Nutty Crunch Surprise*, *Wonka Bar - Fudge Mallows*, *Wonka Bar -Scrumdiddlyumptious*
- **Wicked Choccy's** (`32.0762, -81.0884`, Savannah, GA): *Wonka Bar - Milk Chocolate*, *Wonka Bar - Triple Dazzle Caramel*
- **Sugar Shack** (`48.1191, -96.1812`, Thief River Falls, MN): *Laffy Taffy*, *SweeTARTS*, *Nerds*, *Fun Dip*, *Fizzy Lifting Drinks*
- **Secret Factory** (`41.4463, -90.5655`, Rock Island, IL): *Everlasting Gobstopper*, *Lickable Wallpaper*, *Wonka Gum*
- **The Other Factory** (`35.1175, -89.9711`, Memphis, TN): *Hair Toffee*, *Kazookles*

Because each SKU is tied to a single factory, Arizona ships chocolate bars to New England and Florida while Georgia ships chocolate bars to California and Washington. For an e-commerce and wholesale distributor selling heat-sensitive chocolates (96.6% of total orders), long cross-country routes create slow delivery, high freight costs, and warm-weather spoilage risk. Management lacked a simulation tool to test alternate plant assignments and check profit impact before making changes.

---

## 2. Data Preparation and Exploratory Data Analysis (EDA)

### 2.1 Fixing the Date-Shift Artifact in the Raw CSV
Subtracting raw `Ship Date` minus `Order Date` in `Nassau Candy Distributor.csv` (`10,194` rows) initially produced values between `904` and `1,642` days. Checking `Order ID` prefixes (`US-2021-...` through `CA-2024-...`) alongside `Order Date` (`2024-2025`) and `Ship Date` (`2026-2030`) revealed how the dates were shifted in the source export:
1. Original `Order Date` years (`2021-2024`) were compressed into `2024` (for `2021-2022`) and `2025` (for `2023-2024`).
2. `Ship Date` was shifted forward by exactly `+2,000` days from the original `Order ID` year.

Restoring the original year from `Order ID` and subtracting `2,000` days from `Ship Date` worked with zero date errors across all `10,194` rows and recovered realistic shipping lead times (`0-11` days) matching each carrier tier:
- **Same Day** (`n = 547`): mean `0.04` days (std `0.21`, range `0-1`)
- **First Class** (`n = 1,548`): mean `2.18` days (std `0.77`, range `1-4`)
- **Second Class** (`n = 1,979`): mean `3.24` days (std `1.19`, range `1-5`)
- **Standard Class** (`n = 6,120`): mean `5.00` days (std `1.02`, range `3-11`)

### 2.2 Geocoding, Outlier Removal, and Feature Encoding
Using `pgeocode` with state-centroid fallback, all `654` unique postal zones (`631` U.S. 5-digit ZIP codes, including zero-padded 4-digit codes, and `23` Canadian 3-character FSAs) were mapped to coordinates with zero missing values. Haversine distances were calculated from each order's assigned factory and from all five candidate plants.

To remove extreme anomalies without deleting valid high-priced orders like *Lickable Wallpaper* (`$20.00/unit`), interquartile-range fencing was applied to `lead_time_days` (`Q1 = 3.0`, `Q3 = 5.0`, `IQR = 2.0`, upper fence `= 8.0` days). This removed `2` extreme `11`-day Canadian orders (`Row ID 1699` and `1700`, `5,107.95 km` haul), leaving **`10,192` clean shipments** (`mean = 3.9605` days, `std = 1.7415`). Numerical columns (`distance_km`, `Units`, `Sales`, `Cost`, `Gross Profit`, `unit_price`, `gross_margin_pct`, `order_month`, `order_dayofweek`) were scaled with `StandardScaler`, and categorical columns (`Region`, `Ship Mode`, `Division`, `Product Name`, `Origin Factory`) were one-hot encoded into a `(10192, 40)` feature matrix.

### 2.3 Key EDA Insights

![Factory Volume and Distance Decomposition](figures/fig1_eda_factory_distance_orders.png)

1. **Heavy Reliance on Two Plants:** *Lot's O' Nuts* (`5,690` orders, `55.8%`) and *Wicked Choccy's* (`4,152` orders, `40.7%`) handle `96.6%` of all orders. Central plants in Illinois (`2.1%`), Tennessee (`1.0%`), and Minnesota (`0.3%`) carry very little volume.
2. **Avoidable Transit Distance:** Mean shipping distance is `2,008.5 km`, compared to `818.36 km` if orders shipped from the nearest plant. About `68.34%` of orders ship from a non-nearest factory.
3. **Freight Pressure on Thin-Margin Items:** Total sales are `$141,726.03` with `$93,402.80` gross profit, while estimated freight costs `$36,322.79` (`38.9%` of gross profit). Low-margin *Kazookles* (`7.69%` margin, `$0.25/unit` profit) and low-price *Wonka Gum* (`$1.25/unit`, `$0.65/unit` profit) lose money quickly on long-haul or expedited routes.

![Lead Time by Ship Mode and Region](figures/fig2_lead_time_by_mode_and_region.png)

---

## 3. Predictive Modeling and Evaluation

Three regression models were trained using an 80/20 stratified holdout split (`8,153` train / `2,039` test) and 5-fold cross-validation:

| Model | Holdout RMSE (d) | Holdout MAE (d) | Holdout R² | 5-Fold CV RMSE (d) | 5-Fold CV R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Regressor (Selected)** | **0.9919** | **0.8070** | **0.6803** | **0.9736 ± 0.0193** | **0.6870** |
| Gradient Boosting Regressor | 0.9989 | 0.8170 | 0.6757 | 0.9813 ± 0.0193 | 0.6821 |
| Linear Regression (Baseline) | 1.0133 | 0.8239 | 0.6663 | 0.9937 ± 0.0192 | 0.6740 |

![Model Comparison and Feature Importances](figures/fig3_model_comparison_feature_importance.png)

Random Forest Regressor delivered the lowest error and highest cross-validated `R²` (`0.6870`). Feature importance scores show that `Ship Mode` accounts for most of the historical dispatch variation (`Standard Class`: `0.717`, `Same Day`: `0.154`), followed by `distance_km` (`0.032`) and order calendar features (`order_month`: `0.013`, `order_dayofweek`: `0.009`). Because historical synthetic ship dates had low correlation with physical distance (`r = 0.0058`), the simulation engine combines the Random Forest baseline with a transparent carrier-tier transit elasticity (`0.75`, `0.50`, `0.25`, and `0.05` days per `1,000 km` for Standard, Second, First, and Same Day tiers).

---

## 4. Route and Region-Product Clustering

K-Means clustering across `119` Factory-to-State routes (`>= 5` orders) achieved its highest Silhouette Score at `k = 4` (`0.3235`):

| Cluster | Routes | Orders | Avg Lead Time (d) | Avg Distance (km) | Excess Dist (km) | Slow Rate (>=5d) | Avg Margin (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Suboptimal High-Excess-Distance Corridors** | 44 | 4,545 | 3.93 | 2,839.3 | 2,100.5 | 38.3% | 67.4% |
| **Moderate Regional Transition Routes** | 61 | 5,322 | 3.93 | 1,163.1 | 381.0 | 38.7% | 63.1% |
| **Congested Long-Haul Slow Routes** | 10 | 114 | 4.80 | 2,525.0 | 1,297.4 | 71.4% | 68.3% |
| **Low-Margin Vulnerable Routes** | 4 | 51 | 3.75 | 1,643.0 | 687.5 | 31.9% | 9.8% |

At the `Region x Product` level, the most congested high-volume combinations are:
1. **Pacific | Wonka Bar - Milk Chocolate** (*Wicked Choccy's* GA): `666` orders, `3,450.8 km` avg distance (`2,508.4 km` excess).
2. **Pacific | Wonka Bar - Triple Dazzle Caramel** (*Wicked Choccy's* GA): `676` orders, `3,474.4 km` avg distance (`2,523.1 km` excess).
3. **Gulf | Wonka Bar -Scrumdiddlyumptious** (*Lot's O' Nuts* AZ): `310` orders, `2,704.4 km` avg distance (`2,257.2 km` excess).
4. **Atlantic Wonka Bars from Arizona** (*Scrumdiddlyumptious*, *Fudge Mallows*, *Nutty Crunch Surprise*): `1,659` combined orders traveling `~3,310 km`.

![Route Clusters and Simulation Heatmap](figures/fig4_route_clusters_and_heatmap.png)

---

## 5. Scenario Simulation and Recommendations

### 5.1 Single-Plant Consolidation vs. Regional Multi-Hub Allocation
- **Single-Factory Consolidation:** If each SKU must stay at one factory, moving all five Wonka Bars to centrally located **Secret Factory** (Rock Island, IL) reduces chocolate distances from `1,844-2,166 km` to `1,504-1,538 km`, trims lead times by `5.15%-9.67%`, and saves `$8,804.37` in freight.
- **Regional Multi-Hub Allocation (Recommended):** Allowing regional co-production across the five existing plants produces substantially larger gains under a balanced `50%` speed / `50%` profit weighting:

| KPI | Baseline (Static) | Recommended (Multi-Hub) | Improvement |
| :--- | :---: | :---: | :---: |
| **Average Shipping Lead Time** | `3.961 days` | `3.313 days` | **-16.36% Lead Time Reduction** |
| **Average Shipping Distance** | `2,008.5 km` | `915.1 km` | **-54.44% Distance Reduction** |
| **Total Freight Estimate** | `$36,322.79` | `$16,430.29` | **+$19,892.50 Freight Savings** |
| **Net Profit (After Freight)** | `$57,080.01` | `$76,972.51` | **+34.85% Net Profit Uplift** |
| **Profit Impact Stability** | - | **100.0%** | No profit erosion |
| **Scenario Confidence Score** | - | **87.8 / 100** | High reliability |
| **Recommendation Coverage** | - | **63.42%** | 43 of 53 active lanes |

![Reallocation Regional Impact and Top 10 Lanes](figures/fig5_reallocation_impact.png)

### 5.2 Top 10 Recommended Reallocations

| Rank | Region | Product Name | From -> To | Orders | Dist (km) | LT Gain | Freight Saved | Confidence |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | Pacific | Wonka Bar - Triple Dazzle Caramel | Wicked Choccy's -> Lot's O' Nuts | 676 | 3,474 -> 959 | 37.46% | `$3,098.15` | 88.8 |
| 2 | Pacific | Wonka Bar - Milk Chocolate | Wicked Choccy's -> Lot's O' Nuts | 666 | 3,451 -> 954 | 36.23% | `$3,077.81` | 88.8 |
| 3 | Atlantic | Wonka Bar -Scrumdiddlyumptious | Lot's O' Nuts -> Wicked Choccy's | 621 | 3,322 -> 1,137 | 32.52% | `$2,408.54` | 88.8 |
| 4 | Atlantic | Wonka Bar - Fudge Mallows | Lot's O' Nuts -> Wicked Choccy's | 548 | 3,304 -> 1,130 | 31.55% | `$2,054.42` | 88.8 |
| 5 | Atlantic | Wonka Bar - Nutty Crunch Surprise | Lot's O' Nuts -> Wicked Choccy's | 490 | 3,311 -> 1,127 | 32.76% | `$1,954.72` | 88.8 |
| 6 | Gulf | Wonka Bar -Scrumdiddlyumptious | Lot's O' Nuts -> Wicked Choccy's | 310 | 2,704 -> 582 | 31.66% | `$1,167.06` | 88.8 |
| 7 | Gulf | Wonka Bar - Fudge Mallows | Lot's O' Nuts -> Wicked Choccy's | 291 | 2,700 -> 604 | 29.98% | `$1,114.08` | 88.8 |
| 8 | Gulf | Wonka Bar - Nutty Crunch Surprise | Lot's O' Nuts -> Wicked Choccy's | 296 | 2,671 -> 587 | 31.96% | `$1,049.24` | 88.8 |
| 9 | Interior | Wonka Bar - Nutty Crunch Surprise | Lot's O' Nuts -> Secret Factory | 452 | 1,939 -> 753 | 18.56% | `$967.17` | 87.3 |
| 10 | Interior | Wonka Bar -Scrumdiddlyumptious | Lot's O' Nuts -> The Other Factory | 459 | 1,875 -> 815 | 15.84% | `$815.35` | 88.4 |

### 5.3 Risk Controls and Rollout Plan
- **Phase 1 (Immediate Rollout):** Enable cross-production of the five Wonka chocolate bars across *Lot's O' Nuts* (Pacific), *Wicked Choccy's* (Atlantic & Gulf), and *Secret Factory* / *The Other Factory* (Interior). These high-confidence lanes (`87-89/100`) capture over 88% of total savings.
- **Phase 2 (Margin Protection):** Keep *Kazookles* (`7.69%` margin) and *Wonka Gum* (`$1.25/unit`) restricted from long-haul air tiers to prevent negative net margins.
- **Phase 3 (Small-Sample Pilots):** Low-volume Sugar SKUs (*Everlasting Gobstopper* `n=3`, *Fun Dip* `n=3`, *Hair Toffee* `n=4`, *Nerds* `n=4`, *Fizzy Lifting Drinks* `n=6`) carry lower confidence scores (`39-55/100`) and should be piloted before changing tooling.

---

## 6. Conclusion

Replacing static factory rules with data-driven regional allocation reduces delivery lead times by **16.36%**, cuts unnecessary shipping distance by **54.44%**, and raises net profit after freight by **+34.85%** without hurting margin safety. All models, clusters, and simulation scenarios can be explored interactively in the Streamlit web application (`app.py`).
