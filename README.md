# Smart Event Outcome Prediction & Market Bias Correction in Decentralized Prediction Markets (Polymarket 2026)

An end-to-end, production-grade **Explainable Machine Learning (XAI)** graduation project evaluating whether behavioral, volatility, momentum, and market-microstructure signals can systematically correct human crowd pricing biases in decentralized prediction markets (**Polymarket**).

---

## 1. Research Overview & Motivation

Prediction markets aggregate dispersed information via continuous order books (CLOB), yet empirical market microstructure literature shows systematic mispricing patterns driven by:
- **Herding & Late Momentum Overreaction:** Rapid price surges prior to resolution that subsequently mean-revert.
- **Volatility & Information Shocks:** Elevated hourly return variance and discrete price shocks ($|\Delta p| \ge 0.10$) signaling noisy retail flow rather than fundamental certainty.
- **Favorite-Longshot & Liquidity Biases:** Thin order books and skewed volume-to-liquidity turnover causing deviations from true calibrated probabilities.

This repository constructs a **strictly leakage-free** evaluation pipeline around **Polymarket 2026** closed binary (`Yes`/`No`) contracts, cutting off all price observations **24 hours prior to market close (`T - 24h`)** and benchmarking four tuned ML classifiers against the raw Polymarket crowd implied probability (`prob_24h`).

---

## 2. Project Architecture

```text
.
├── app.py                              # Interactive 4-Tab Streamlit Presentation Dashboard
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation & execution guide
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py                # Async Polymarket Gamma + CLOB ETL (Parquet + Excel)
│   ├── feature_engineering.py          # Leakage-free T-24h time-series feature extraction
│   └── train_evaluate.py               # 5-Fold CV training, Crowd benchmarking & SHAP XAI
├── data/
│   ├── polymarket_markets_2026.parquet # Normalized market metadata (1,400+ contracts)
│   ├── polymarket_prices_2026.parquet  # Complete hourly CLOB implied-probability histories
│   ├── polymarket_data_2026.xlsx       # Human-readable Excel export (timezone-naive)
│   ├── ml_features_2026.parquet        # Final leakage-free ML feature matrix
│   ├── test_predictions.parquet        # Held-out 20% test predictions (Crowd vs. all models)
│   ├── benchmark_metrics.parquet       # Model leaderboard metrics
│   └── shap_values_test.parquet        # Test-set SHAP attribution matrix
├── models/
│   ├── best_model.pkl                  # Best calibrated sklearn Pipeline (joblib)
│   └── model_metadata.json             # Feature schema, split stats, and best hyperparameters
└── assets/
    ├── model_comparison.png            # 2x2 Benchmark & Calibration comparison figure
    └── shap_summary.png                # Global SHAP importance & beeswarm summary plot
```

---

## 3. Pipeline Methodology

### Stage 1: Automated Live ETL (`src/data_pipeline.py`)
- Asynchronous scraper built with `httpx` + `asyncio` (`asyncio.Semaphore(10)` rate limiting).
- Queries Polymarket's **Gamma API** (`https://gamma-api.polymarket.com/markets`) for resolved 2026 binary (`Yes`/`No`) contracts with `volumeNum >= 5000` and 2 CLOB token IDs (`outcomePrices[0] >= 0.95 -> 1`, `outcomePrices[1] >= 0.95 -> 0`).
- Fetches hourly implied-probability histories from Polymarket's **CLOB API** (`https://clob.polymarket.com/prices-history?market=<yes_token_id>&interval=max&fidelity=60`, automatically backfilling older contracts outside the rolling 30-day window via 7-day `startTs`/`endTs` slices).
- Exports clean relational Parquet datasets plus `data/polymarket_data_2026.xlsx` with timezone-naive timestamps.

### Stage 2: Leakage-Free Feature Engineering (`src/feature_engineering.py`)
- Identifies `actual_close_ts` (last traded CLOB timestamp) for each market and **strictly discards all observations after `actual_close_ts - 24 hours`**.
- Resamples pre-cutoff observations onto a regular 1-hour forward-filled grid (never backfilling) and extracts:
  - **Implied Probability Anchors:** `prob_24h`, `logit_prob_24h`, `prob_48h`, `prob_72h`
  - **Momentum:** `momentum_24h = prob_24h - prob_48h`, `momentum_48h = prob_24h - prob_72h`, `abs_momentum_24h`
  - **Volatility & Shocks:** `volatility_24h`, `volatility_72h`, `volatility_overall`, `max_hourly_jump`, `shock_count` (`|dp| >= 0.10`), `late_shock_flag`
  - **Behavioral Microstructure:** `return_autocorr_lag1` (herding vs. mean-reversion), `distance_from_50`, `prob_entropy`, `log_volume`, `log_liquidity`, `volume_to_liquidity_ratio`, `duration_hours`

### Stage 3: Benchmarking & Explainable AI (`src/train_evaluate.py`)
- Performs a stratified 80/20 train-test split (`random_state=42`) with **5-fold Stratified Cross-Validation** optimizing `neg_brier_score`.
- Trains and tunes **Logistic Regression**, **Random Forest**, **XGBoost**, and **LightGBM**.
- Evaluates all models against the **Crowd Baseline (`prob_24h`)** using **Brier Score** (primary calibration metric), **ROC-AUC**, **Log-Loss**, and **Accuracy**.
- Computes **SHAP (SHapley Additive exPlanations)** attributions on the held-out test set and exports publication figures (`assets/shap_summary.png`, `assets/model_comparison.png`).

### Stage 4: Interactive Dashboard (`app.py`)
A 4-tab Streamlit presentation application featuring:
1. **ML Model vs. Crowd Benchmark:** KPI cards, interactive Plotly comparisons, ROC overlay, and domain-level Brier gains.
2. **Explainable AI (SHAP Insights):** Global attribution, interactive SHAP dependence scatter plots, beeswarm figure, and largest Crowd-vs-ML probability overrides.
3. **Interactive Predictor & Simulator:** Real test-set market inspector (with pre-cutoff CLOB trajectory & local SHAP waterfall) plus a real-time What-If behavioral simulator.
4. **Statistical & Forensic Diagnostics:** Quantile probability calibration curves, pre-cutoff post-shock mean-reversion analysis ($\pm 95\%$ CI), and **Benford's Law** first-digit volume anomaly detection ($Z$-scores & $\chi^2$ test).

---

## 4. Setup & Execution Instructions

### Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Run End-to-End Pipeline
```bash
# 1. Scrape & normalize Polymarket 2026 markets + hourly CLOB histories
python src/data_pipeline.py

# 2. Extract leakage-free features strictly prior to T-24h
python src/feature_engineering.py

# 3. Train & tune ML models, benchmark against Crowd prob_24h, and generate SHAP plots
python src/train_evaluate.py

# 4. Launch the interactive Streamlit presentation dashboard
streamlit run app.py
```
