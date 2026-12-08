# Nassau Candy Distributor: Factory Reallocation & Shipping Optimization

**Author:** Undi Chandra Harsha  
**Role:** Data Analyst Intern (E-Commerce Analytics)  
**Internship Start Date:** October 10, 2026  

## Project Overview

This project analyzes 10,194 historical e-commerce and wholesale candy orders from Nassau Candy Distributor across the United States and Canada. Because products are currently tied to fixed factories regardless of where the customer lives, many orders travel across the country unnecessarily. That drives up delivery lead times, raises freight bills, and squeezes profit margins on lower-priced items.

Using Python, scikit-learn, and Streamlit, I built an end-to-end analytics pipeline and interactive dashboard to:
- Recover accurate shipping lead times after identifying a date-offset issue in the raw CSV.
- Calculate postal-code shipping distances from all 5 factories (`Lot's O' Nuts`, `Wicked Choccy's`, `Sugar Shack`, `Secret Factory`, and `The Other Factory`).
- Train and compare regression models (`Linear Regression`, `Random Forest`, and `Gradient Boosting`) to predict delivery lead times.
- Group shipping lanes with K-Means clustering to spot slow routes and congested region-product pairs.
- Simulate factory reassignments and recommend practical changes that speed up delivery without hurting profit margins.

## Key Results (Balanced 50/50 Priority)

- **Lead Time:** Drops from `3.961` days to `3.313` days (**16.36% faster**).
- **Shipping Distance:** Drops from `2,008.5` km to `915.1` km (**54.44% reduction**).
- **Freight Savings:** Saves **$19,892.50** across the network (**+34.85%** net profit improvement, `100.0%` profit stability).
- **Model Benchmark:** Random Forest Regressor selected (`Holdout RMSE = 0.9919 d`, `MAE = 0.8070 d`, `5-Fold CV R² = 0.6870`).
- **Coverage & Reliability:** `63.42%` of total orders covered (`43` of `53` active region-product lanes) with an `87.8 / 100` confidence score.

## Folder Structure

- `app.py` - Interactive Streamlit dashboard (6 tabs covering EDA, Factory Simulator, What-If Analysis, Recommendations, Risk Panel, and ML/Clustering).
- `notebooks/Nassau_Candy_EDA_and_Modeling.ipynb` - Step-by-step exploratory notebook with data cleaning checks, plots, and model benchmarks.
- `src/` - Modular Python scripts (`config.py`, `data_prep.py`, `modeling.py`, `clustering.py`, `optimization.py`, `generate_figures.py`).
- `data/` - Raw dataset and cleaned/geocoded outputs.
- `artifacts/` - Trained models, precomputed simulation tables, cluster tables, and KPI summaries.
- `reports/` - Research paper, government stakeholder executive summary (Markdown + PDF), and charts.

## How to Run Locally

```powershell
# Install dependencies
pip install -r requirements.txt

# Run the Streamlit dashboard
streamlit run app.py
```
