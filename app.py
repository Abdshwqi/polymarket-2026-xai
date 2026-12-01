"""Interactive Streamlit Presentation Dashboard for Polymarket 2026 XAI.

4 Tabs:
1. ML Model vs. Crowd Benchmark
2. Explainable AI (SHAP Insights)
3. Interactive Market Predictor & Simulator
4. Statistical & Forensic Diagnostics (Calibration, Shock Reversion, Benford's Law)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
ASSETS_DIR = Path("assets")

MARKETS_PATH = DATA_DIR / "polymarket_markets_2026.parquet"
PRICES_PATH = DATA_DIR / "polymarket_prices_2026.parquet"
FEATURES_PATH = DATA_DIR / "ml_features_2026.parquet"
TEST_PREDS_PATH = DATA_DIR / "test_predictions.parquet"
BENCHMARK_PATH = DATA_DIR / "benchmark_metrics.parquet"
SHAP_PATH = DATA_DIR / "shap_values_test.parquet"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

st.set_page_config(
    page_title="Polymarket 2026 XAI | Market Bias Correction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .kpi-card {
        background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 14px 16px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0f172a;
    }
    .kpi-delta-good {
        font-size: 0.82rem;
        font-weight: 600;
        color: #059669;
    }
    .kpi-delta-neutral {
        font-size: 0.82rem;
        font-weight: 500;
        color: #475569;
    }
    .section-note {
        background-color: #f1f5f9;
        border-left: 4px solid #2563eb;
        padding: 10px 14px;
        border-radius: 4px;
        font-size: 0.92rem;
        color: #1e293b;
        margin-bottom: 1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_artifacts() -> dict[str, Any]:
    """Load processed datasets, benchmark tables, SHAP outputs, and metadata."""
    required = [
        MARKETS_PATH,
        PRICES_PATH,
        FEATURES_PATH,
        TEST_PREDS_PATH,
        BENCHMARK_PATH,
        SHAP_PATH,
        BEST_MODEL_PATH,
        METADATA_PATH,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        return {"missing": missing}

    markets_df = pd.read_parquet(MARKETS_PATH)
    features_df = pd.read_parquet(FEATURES_PATH)
    test_preds_df = pd.read_parquet(TEST_PREDS_PATH)
    benchmark_df = pd.read_parquet(BENCHMARK_PATH)
    shap_df = pd.read_parquet(SHAP_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {
        "missing": [],
        "markets_df": markets_df,
        "features_df": features_df,
        "test_preds_df": test_preds_df,
        "benchmark_df": benchmark_df,
        "shap_df": shap_df,
        "metadata": metadata,
    }


@st.cache_resource(show_spinner=False)
def load_best_model():
    """Load serialized scikit-learn pipeline artifact."""
    return joblib.load(BEST_MODEL_PATH)


@st.cache_data(show_spinner="Loading hourly CLOB price histories...")
def load_prices_df() -> pd.DataFrame:
    """Load full hourly CLOB time-series dataset."""
    df = pd.read_parquet(PRICES_PATH)
    df["market_id"] = df["market_id"].astype(str)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


@st.cache_data(show_spinner="Computing pre-cutoff shock mean-reversion trajectories...")
def compute_post_shock_reversion(
    shock_threshold: float = 0.10,
    cutoff_hours: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure pre-cutoff post-shock cumulative probability drift (+1h..+24h).

    Strictly filters out the final `cutoff_hours` before `actual_close_ts` and
    requires the post-shock evaluation horizon (+24h) to remain pre-cutoff so
    no post-cutoff resolution data enters the shock diagnostics.
    """
    prices = load_prices_df()
    horizons = [1, 3, 6, 12, 24]
    records: list[dict[str, Any]] = []

    for mid, grp in prices.groupby("market_id", sort=False):
        grp = grp.sort_values("timestamp")
        close_ts = grp["timestamp"].max()
        cutoff_ts = close_ts - pd.Timedelta(hours=cutoff_hours)
        pre = grp[grp["timestamp"] <= cutoff_ts]
        if len(pre) < 30:
            continue

        s = pre.set_index("timestamp")["probability"]
        s = s[~s.index.duplicated(keep="last")]
        idx = pd.date_range(s.index.min().floor("1h"), cutoff_ts.floor("1h"), freq="1h", tz="UTC")
        hourly = s.reindex(s.index.union(idx)).sort_index().ffill().loc[idx].dropna()
        if len(hourly) < 30:
            continue

        diffs = hourly.diff()
        shock_positions = np.where(diffs.abs().to_numpy() >= shock_threshold)[0]
        vals = hourly.to_numpy()
        diff_vals = diffs.to_numpy()

        last_shock_pos = -999
        for pos in shock_positions:
            # De-cluster consecutive hourly shocks within 12 hours
            if pos - last_shock_pos < 12:
                continue
            if pos + 24 >= len(vals):
                continue
            last_shock_pos = int(pos)
            shock_size = float(diff_vals[pos])
            direction = 1.0 if shock_size > 0 else -1.0
            row: dict[str, Any] = {
                "market_id": mid,
                "shock_size": shock_size,
                "abs_shock": abs(shock_size),
                "direction": "Positive Shock (Up)" if direction > 0 else "Negative Shock (Down)",
            }
            for h in horizons:
                signed_drift = direction * float(vals[pos + h] - vals[pos])
                row[f"h_{h}"] = signed_drift
            records.append(row)

    if not records:
        return pd.DataFrame(), pd.DataFrame()

    events_df = pd.DataFrame(records)
    summary_rows: list[dict[str, Any]] = []
    for grp_name, sub in [("All Shocks", events_df), ("Positive Shock (Up)", events_df[events_df["shock_size"] > 0]), ("Negative Shock (Down)", events_df[events_df["shock_size"] < 0])]:
        if sub.empty:
            continue
        summary_rows.append({"Group": grp_name, "Horizon (h)": 0, "Mean Directional Drift": 0.0, "SE": 0.0, "N": len(sub)})
        for h in horizons:
            col = sub[f"h_{h}"].dropna()
            mean_val = float(col.mean())
            se_val = float(col.std(ddof=1) / np.sqrt(len(col))) if len(col) > 1 else 0.0
            summary_rows.append(
                {
                    "Group": grp_name,
                    "Horizon (h)": h,
                    "Mean Directional Drift": mean_val,
                    "SE": se_val,
                    "N": len(col),
                }
            )
    return pd.DataFrame(summary_rows), events_df


def compute_benford_diagnostics(volumes: pd.Series) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run Benford's Law first-digit test and Z-score anomaly detection on volumes."""
    valid = pd.to_numeric(volumes, errors="coerce").dropna()
    valid = valid[valid > 0]
    first_digits = valid.apply(lambda v: int(f"{v:.12e}"[0]))
    first_digits = first_digits[first_digits.between(1, 9)]
    n = len(first_digits)

    counts = first_digits.value_counts().reindex(range(1, 10), fill_value=0)
    rows: list[dict[str, Any]] = []
    for d in range(1, 10):
        obs_cnt = int(counts.loc[d])
        obs_pct = obs_cnt / n if n > 0 else 0.0
        exp_pct = float(np.log10(1.0 + 1.0 / d))
        se = np.sqrt(exp_pct * (1.0 - exp_pct) / n) if n > 0 else 1.0
        z_score = (obs_pct - exp_pct) / se if se > 0 else 0.0
        rows.append(
            {
                "Leading Digit": d,
                "Observed Count": obs_cnt,
                "Observed %": obs_pct * 100.0,
                "Benford Expected %": exp_pct * 100.0,
                "Deviation (pp)": (obs_pct - exp_pct) * 100.0,
                "Z-Score": float(z_score),
                "Status (|Z| > 1.96)": "Anomaly Flag" if abs(z_score) > 1.96 else "Normal",
            }
        )

    benford_df = pd.DataFrame(rows)
    expected_counts = np.array([np.log10(1.0 + 1.0 / d) * n for d in range(1, 10)])
    observed_counts = benford_df["Observed Count"].to_numpy(dtype=float)
    chi2_stat, p_val = stats.chisquare(f_obs=observed_counts, f_exp=expected_counts)
    mad = float(np.mean(np.abs(benford_df["Observed %"] - benford_df["Benford Expected %"]) / 100.0))

    summary = {
        "n": int(n),
        "chi2": float(chi2_stat),
        "p_value": float(p_val),
        "mad": mad,
    }
    return benford_df, summary


def render_kpi_card(title: str, value: str, delta_text: str, good: bool = True) -> None:
    """Render styled HTML KPI card."""
    delta_cls = "kpi-delta-good" if good else "kpi-delta-neutral"
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{title}</div>
            <div class="kpi-value">{value}</div>
            <div class="{delta_cls}">{delta_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the complete 4-tab Streamlit presentation dashboard."""
    artifacts = load_artifacts()
    if artifacts.get("missing"):
        st.error(
            "Required pipeline artifacts are missing. Run the ETL, feature engineering, "
            "and training scripts first:\n\n"
            "`python src/data_pipeline.py`\n`python src/feature_engineering.py`\n`python src/train_evaluate.py`\n\n"
            f"Missing: {', '.join(artifacts['missing'])}"
        )
        return

    markets_df: pd.DataFrame = artifacts["markets_df"]
    features_df: pd.DataFrame = artifacts["features_df"]
    test_preds_df: pd.DataFrame = artifacts["test_preds_df"]
    benchmark_df: pd.DataFrame = artifacts["benchmark_df"]
    shap_df: pd.DataFrame = artifacts["shap_df"]
    metadata: dict[str, Any] = artifacts["metadata"]
    best_model = load_best_model()

    best_model_name: str = metadata["best_model_name"]
    feature_cols: list[str] = metadata["feature_columns"]
    display_map: dict[str, str] = metadata["feature_display_names"]

    # Header
    st.title("Smart Event Outcome Prediction & Market Bias Correction")
    st.caption(
        "Decentralized Prediction Markets (Polymarket 2026) | Leakage-Free Pre-Cutoff Modeling (T-24h) & Explainable AI (SHAP)"
    )

    # Sidebar
    with st.sidebar:
        st.header("Research Corpus Summary")
        st.metric("Scraped Closed Markets (2026)", f"{len(markets_df):,}")
        st.metric("ML Feature Dataset (>=72h)", f"{len(features_df):,}")
        st.metric("Held-Out Test Set (20%)", f"{len(test_preds_df):,}")
        st.metric("Test Positive Rate (YES)", f"{100.0 * test_preds_df['actual_outcome'].mean():.1f}%")
        st.divider()
        st.subheader("Selected Champion Model")
        st.success(f"**{best_model_name}**")
        crowd_row = benchmark_df[benchmark_df["Model"] == "Crowd Baseline (prob_24h)"].iloc[0]
        best_row = benchmark_df[benchmark_df["Model"] == best_model_name].iloc[0]
        brier_gain = crowd_row["Brier Score"] - best_row["Brier Score"]
        st.write(f"- **Test Brier:** `{best_row['Brier Score']:.4f}` (vs `{crowd_row['Brier Score']:.4f}`)")
        st.write(f"- **Brier Skill Gain:** `{brier_gain:+.4f}`")
        st.write(f"- **Test ROC-AUC:** `{best_row['ROC-AUC']:.4f}`")
        st.divider()
        st.caption(
            "Zero-Leakage Guarantee: All features are extracted strictly prior to "
            "`actual_close_ts - 24h`."
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. ML Model vs. Crowd Benchmark",
            "2. Explainable AI (SHAP Insights)",
            "3. Interactive Predictor & Simulator",
            "4. Statistical & Forensic Diagnostics",
        ]
    )

    # =========================================================================
    # TAB 1: ML MODEL VS. CROWD BENCHMARK
    # =========================================================================
    with tab1:
        st.markdown(
            '<div class="section-note"><strong>Objective:</strong> Evaluate whether Explainable Machine Learning trained on '
            'pre-cutoff momentum, volatility, autocorrelation, and microstructure signals achieves superior calibration '
            '(lower Brier Score &amp; Log-Loss) and discrimination (higher ROC-AUC) than raw Polymarket crowd odds at T-24h.</div>',
            unsafe_allow_html=True,
        )

        c1, c2, c3, c4 = st.columns(4)
        brier_pct_imp = 100.0 * (crowd_row["Brier Score"] - best_row["Brier Score"]) / max(crowd_row["Brier Score"], 1e-9)
        auc_delta = best_row["ROC-AUC"] - crowd_row["ROC-AUC"]
        ll_delta = crowd_row["Log-Loss"] - best_row["Log-Loss"]
        acc_delta = (best_row["Accuracy"] - crowd_row["Accuracy"]) * 100.0

        with c1:
            render_kpi_card(
                f"Best ML Brier ({best_model_name})",
                f"{best_row['Brier Score']:.4f}",
                f"{brier_pct_imp:+.2f}% improvement vs Crowd ({crowd_row['Brier Score']:.4f})",
                good=brier_pct_imp > 0,
            )
        with c2:
            render_kpi_card(
                "ML Test ROC-AUC",
                f"{best_row['ROC-AUC']:.4f}",
                f"{auc_delta:+.4f} vs Crowd ({crowd_row['ROC-AUC']:.4f})",
                good=auc_delta >= 0,
            )
        with c3:
            render_kpi_card(
                "ML Test Log-Loss",
                f"{best_row['Log-Loss']:.4f}",
                f"{ll_delta:+.4f} lower loss vs Crowd ({crowd_row['Log-Loss']:.4f})",
                good=ll_delta > 0,
            )
        with c4:
            render_kpi_card(
                "ML Test Accuracy",
                f"{100.0 * best_row['Accuracy']:.2f}%",
                f"{acc_delta:+.2f} pp vs Crowd ({100.0 * crowd_row['Accuracy']:.2f}%)",
                good=acc_delta >= 0,
            )

        st.markdown("### Model Leaderboard & Metric Comparison")
        col_left, col_right = st.columns([1.25, 1.0])

        with col_left:
            fig_bench = make_subplots(
                rows=1,
                cols=2,
                subplot_titles=("Brier Score (Lower is Better)", "ROC-AUC (Higher is Better)"),
                shared_yaxes=True,
            )
            colors = [
                "#64748b" if "Crowd" in m else ("#059669" if m == best_model_name else "#3b82f6")
                for m in benchmark_df["Model"]
            ]
            fig_bench.add_trace(
                go.Bar(
                    y=benchmark_df["Model"],
                    x=benchmark_df["Brier Score"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{v:.4f}" for v in benchmark_df["Brier Score"]],
                    textposition="outside",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
            fig_bench.add_trace(
                go.Bar(
                    y=benchmark_df["Model"],
                    x=benchmark_df["ROC-AUC"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{v:.4f}" for v in benchmark_df["ROC-AUC"]],
                    textposition="outside",
                    showlegend=False,
                ),
                row=1,
                col=2,
            )
            fig_bench.update_yaxes(autorange="reversed")
            fig_bench.update_xaxes(range=[0, max(benchmark_df["Brier Score"]) * 1.25], row=1, col=1)
            fig_bench.update_xaxes(
                range=[max(0.4, min(benchmark_df["ROC-AUC"]) - 0.05), min(1.03, max(benchmark_df["ROC-AUC"]) + 0.05)],
                row=1,
                col=2,
            )
            fig_bench.update_layout(height=360, margin=dict(l=10, r=20, t=40, b=20), template="plotly_white")
            st.plotly_chart(fig_bench, width="stretch")

        with col_right:
            y_true = test_preds_df["actual_outcome"].to_numpy()
            fpr_c, tpr_c, _ = roc_curve(y_true, test_preds_df["crowd_prob"])
            fpr_m, tpr_m, _ = roc_curve(y_true, test_preds_df["ml_prob"])

            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=fpr_m,
                    y=tpr_m,
                    mode="lines",
                    name=f"{best_model_name} (AUC={roc_auc_score(y_true, test_preds_df['ml_prob']):.4f})",
                    line=dict(color="#059669", width=3),
                )
            )
            fig_roc.add_trace(
                go.Scatter(
                    x=fpr_c,
                    y=tpr_c,
                    mode="lines",
                    name=f"Crowd prob_24h (AUC={roc_auc_score(y_true, test_preds_df['crowd_prob']):.4f})",
                    line=dict(color="#64748b", width=2.5, dash="dash"),
                )
            )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Chance",
                    line=dict(color="#cbd5e1", width=1.5, dash="dot"),
                )
            )
            fig_roc.update_layout(
                title="Test-Set ROC Curve: ML vs. Crowd",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=360,
                template="plotly_white",
                legend=dict(x=0.45, y=0.08),
                margin=dict(l=10, r=10, t=40, b=20),
            )
            st.plotly_chart(fig_roc, width="stretch")

        st.markdown("### Full Benchmark Metrics Table")
        styled_bench = benchmark_df.copy()
        st.dataframe(
            styled_bench.style.format(
                {
                    "CV Brier Score": "{:.4f}",
                    "Brier Score": "{:.4f}",
                    "ROC-AUC": "{:.4f}",
                    "Log-Loss": "{:.4f}",
                    "Accuracy": "{:.2%}",
                }
            ).highlight_min(subset=["Brier Score", "Log-Loss"], color="#d1fae5").highlight_max(
                subset=["ROC-AUC", "Accuracy"], color="#d1fae5"
            ),
            width="stretch",
            hide_index=True,
        )

        # Category-level Brier Breakdown
        cat_rows = []
        for cat, sub in test_preds_df.groupby("category"):
            if len(sub) < 5:
                continue
            y_sub = sub["actual_outcome"].to_numpy()
            cb = float(brier_score_loss(y_sub, np.clip(sub["crowd_prob"], 0, 1)))
            mb = float(brier_score_loss(y_sub, np.clip(sub["ml_prob"], 0, 1)))
            cat_rows.append(
                {
                    "Category": cat,
                    "Test Markets": len(sub),
                    "Crowd Brier": cb,
                    f"{best_model_name} Brier": mb,
                    "Brier Gain (Crowd - ML)": cb - mb,
                }
            )
        if cat_rows:
            cat_df = pd.DataFrame(cat_rows).sort_values("Brier Gain (Crowd - ML)", ascending=False)
            st.markdown("### Domain Breakdown: Where ML Corrects Crowd Biases Most")
            fig_cat = px.bar(
                cat_df,
                x="Category",
                y=["Crowd Brier", f"{best_model_name} Brier"],
                barmode="group",
                color_discrete_sequence=["#64748b", "#059669"],
                title="Test Brier Score by Market Domain (Lower is Better)",
                template="plotly_white",
            )
            fig_cat.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=20))
            st.plotly_chart(fig_cat, width="stretch")

        with st.expander("View Static Publication Benchmark Figure (assets/model_comparison.png)"):
            comp_img = ASSETS_DIR / "model_comparison.png"
            if comp_img.exists():
                st.image(str(comp_img), width="stretch")

    # =========================================================================
    # TAB 2: EXPLAINABLE AI (SHAP INSIGHTS)
    # =========================================================================
    with tab2:
        st.markdown(
            '<div class="section-note"><strong>Explainable AI (SHAP):</strong> Decomposes each prediction into exact additive '
            'feature contributions, revealing <em>why</em> the model adjusts raw crowd probabilities—for instance, penalizing '
            'overheated late herding momentum, discounting high pre-cutoff volatility, or adjusting for favorite-longshot miscalibration.</div>',
            unsafe_allow_html=True,
        )

        shap_cols = [f"shap_{c}" for c in feature_cols]
        shap_matrix = shap_df[shap_cols].to_numpy(dtype=float)
        mean_abs_shap = np.abs(shap_matrix).mean(axis=0)
        imp_df = (
            pd.DataFrame(
                {
                    "Feature": feature_cols,
                    "Feature Label": [display_map.get(c, c) for c in feature_cols],
                    "Mean |SHAP|": mean_abs_shap,
                }
            )
            .sort_values("Mean |SHAP|", ascending=False)
            .reset_index(drop=True)
        )

        col_s1, col_s2 = st.columns([1.0, 1.25])
        with col_s1:
            fig_imp = px.bar(
                imp_df.head(14).iloc[::-1],
                x="Mean |SHAP|",
                y="Feature Label",
                orientation="h",
                color="Mean |SHAP|",
                color_continuous_scale="Blues",
                title=f"Global Feature Attribution ({best_model_name})",
                template="plotly_white",
            )
            fig_imp.update_layout(height=470, coloraxis_showscale=False, margin=dict(l=10, r=15, t=40, b=20))
            st.plotly_chart(fig_imp, width="stretch")

        with col_s2:
            selectable_feats = imp_df["Feature"].tolist()
            default_idx = selectable_feats.index("momentum_24h") if "momentum_24h" in selectable_feats else 0
            chosen_feat = st.selectbox(
                "Inspect SHAP Dependence (Feature Value vs. Model Bias Correction)",
                options=selectable_feats,
                index=default_idx,
                format_func=lambda c: display_map.get(c, c),
            )
            fig_dep = px.scatter(
                x=test_preds_df[chosen_feat],
                y=shap_df[f"shap_{chosen_feat}"],
                color=test_preds_df["prob_24h"],
                color_continuous_scale="RdBu_r",
                labels={
                    "x": display_map.get(chosen_feat, chosen_feat),
                    "y": f"SHAP Impact on Log-Odds ({chosen_feat})",
                    "color": "Crowd Prob (T-24h)",
                },
                hover_name=test_preds_df["question"].str.slice(0, 75),
                title=f"SHAP Dependence Plot: {display_map.get(chosen_feat, chosen_feat)}",
                template="plotly_white",
            )
            fig_dep.add_hline(y=0.0, line_dash="dash", line_color="#64748b")
            fig_dep.update_layout(height=410, margin=dict(l=10, r=10, t=40, b=20))
            st.plotly_chart(fig_dep, width="stretch")

        st.markdown("### Publication-Grade SHAP Summary & Beeswarm Plot")
        shap_img = ASSETS_DIR / "shap_summary.png"
        if shap_img.exists():
            st.image(str(shap_img), width="stretch")

        st.markdown("### Largest Crowd-vs-ML Probability Overrides (Test Set)")
        overrides = test_preds_df.copy()
        overrides["abs_correction"] = overrides["prob_correction"].abs()
        overrides["crowd_sq_err"] = (overrides["crowd_prob"] - overrides["actual_outcome"]) ** 2
        overrides["ml_sq_err"] = (overrides["ml_prob"] - overrides["actual_outcome"]) ** 2
        overrides["ML Improved?"] = np.where(overrides["ml_sq_err"] < overrides["crowd_sq_err"], "Yes", "No")
        top_overrides = overrides.sort_values("abs_correction", ascending=False).head(12)[
            [
                "question",
                "category",
                "crowd_prob",
                "ml_prob",
                "prob_correction",
                "momentum_24h",
                "volatility_24h",
                "actual_outcome",
                "ML Improved?",
            ]
        ]
        st.dataframe(
            top_overrides.style.format(
                {
                    "crowd_prob": "{:.3f}",
                    "ml_prob": "{:.3f}",
                    "prob_correction": "{:+.3f}",
                    "momentum_24h": "{:+.3f}",
                    "volatility_24h": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    # =========================================================================
    # TAB 3: INTERACTIVE MARKET PREDICTOR & SIMULATOR
    # =========================================================================
    with tab3:
        st.markdown(
            '<div class="section-note"><strong>Market Predictor &amp; Simulator:</strong> Inspect any real closed 2026 contract '
            'from the held-out test set alongside its local SHAP attribution and pre-cutoff price trajectory, or run live '
            'stress-tests using the What-If Behavioral Simulator.</div>',
            unsafe_allow_html=True,
        )

        st.subheader("A. Real Test-Set Market Inspector")
        f_col1, f_col2 = st.columns([1.0, 2.5])
        with f_col1:
            cats = ["All Categories"] + sorted(test_preds_df["category"].dropna().unique().tolist())
            sel_cat = st.selectbox("Filter by Domain Category", cats)

        filtered_test = test_preds_df if sel_cat == "All Categories" else test_preds_df[test_preds_df["category"] == sel_cat]
        filtered_test = filtered_test.reset_index(drop=True)

        with f_col2:
            sel_idx = st.selectbox(
                "Select a Real 2026 Polymarket Contract (Held-Out Test Set)",
                options=filtered_test.index.tolist(),
                format_func=lambda i: f"[{filtered_test.loc[i, 'category']}] {filtered_test.loc[i, 'question'][:95]} (Vol: ${filtered_test.loc[i, 'volume_usd']:,.0f})",
            )

        sel_row = filtered_test.loc[sel_idx]
        crowd_p = float(sel_row["crowd_prob"])
        ml_p = float(sel_row["ml_prob"])
        actual_y = int(sel_row["actual_outcome"])
        crowd_err = (crowd_p - actual_y) ** 2
        ml_err = (ml_p - actual_y) ** 2

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card(
                "Crowd Implied Prob (T-24h)",
                f"{100.0 * crowd_p:.1f}%",
                f"Brier Error: {crowd_err:.4f}",
                good=False,
            )
        with m2:
            render_kpi_card(
                f"ML Prediction ({best_model_name})",
                f"{100.0 * ml_p:.1f}%",
                f"Correction: {(ml_p - crowd_p) * 100.0:+.1f} pp | Brier: {ml_err:.4f}",
                good=ml_err <= crowd_err,
            )
        with m3:
            outcome_label = "YES (1)" if actual_y == 1 else "NO (0)"
            render_kpi_card(
                "Actual Resolved Outcome",
                outcome_label,
                "ML outperformed Crowd" if ml_err < crowd_err else ("Tie" if ml_err == crowd_err else "Crowd closer"),
                good=ml_err <= crowd_err,
            )
        with m4:
            render_kpi_card(
                "Contract Volume & Volatility",
                f"${sel_row['volume_usd']:,.0f}",
                f"24h Vol: {sel_row['volatility_24h']:.4f} | Mom24h: {sel_row['momentum_24h']:+.3f}",
                good=True,
            )

        # Plot price trajectory + local SHAP waterfall side by side
        p_col, w_col = st.columns([1.2, 1.0])

        with p_col:
            prices_all = load_prices_df()
            mkt_prices = prices_all[prices_all["market_id"] == str(sel_row["market_id"])].sort_values("timestamp")
            cutoff_ts = pd.to_datetime(sel_row["cutoff_ts"], utc=True)
            pre_pts = mkt_prices[mkt_prices["timestamp"] <= cutoff_ts]
            post_pts = mkt_prices[mkt_prices["timestamp"] > cutoff_ts]

            fig_ts = go.Figure()
            fig_ts.add_trace(
                go.Scatter(
                    x=pre_pts["timestamp"],
                    y=pre_pts["probability"],
                    mode="lines",
                    name="Pre-Cutoff History (Model Input)",
                    line=dict(color="#2563eb", width=2.5),
                )
            )
            if not post_pts.empty:
                fig_ts.add_trace(
                    go.Scatter(
                        x=post_pts["timestamp"],
                        y=post_pts["probability"],
                        mode="lines",
                        name="Final 24h (Masked / Zero-Leakage)",
                        line=dict(color="#94a3b8", width=1.8, dash="dot"),
                    )
                )
            fig_ts.add_vline(x=cutoff_ts, line_dash="dash", line_color="#dc2626")
            fig_ts.add_annotation(
                x=cutoff_ts,
                y=1.02,
                yref="paper",
                text="T-24h Cutoff",
                showarrow=False,
                font=dict(color="#dc2626", size=11),
            )
            fig_ts.update_layout(
                title="Hourly CLOB Implied Probability Trajectory",
                xaxis_title="Timestamp (UTC)",
                yaxis_title="Implied Probability (Yes)",
                yaxis=dict(range=[-0.03, 1.05]),
                height=370,
                template="plotly_white",
                legend=dict(orientation="h", yanchor="bottom", y=-0.28),
                margin=dict(l=10, r=10, t=40, b=40),
            )
            st.plotly_chart(fig_ts, width="stretch")

        with w_col:
            shap_row = shap_df[shap_df["market_id"] == str(sel_row["market_id"])].iloc[0]
            local_vals = np.array([float(shap_row[f"shap_{c}"]) for c in feature_cols])
            top_local_idx = np.argsort(np.abs(local_vals))[-10:]
            wf_df = pd.DataFrame(
                {
                    "Feature": [display_map.get(feature_cols[i], feature_cols[i]) for i in top_local_idx],
                    "SHAP": [local_vals[i] for i in top_local_idx],
                }
            )
            wf_colors = ["#059669" if v >= 0 else "#dc2626" for v in wf_df["SHAP"]]
            fig_wf = go.Figure(
                go.Bar(
                    x=wf_df["SHAP"],
                    y=wf_df["Feature"],
                    orientation="h",
                    marker_color=wf_colors,
                    text=[f"{v:+.3f}" for v in wf_df["SHAP"]],
                    textposition="outside",
                )
            )
            fig_wf.add_vline(x=0.0, line_color="#475569", line_width=1)
            fig_wf.update_layout(
                title="Local SHAP Drivers (Top 10 Features for This Market)",
                xaxis_title="SHAP Contribution (Green pushes YES, Red pushes NO)",
                height=370,
                template="plotly_white",
                margin=dict(l=10, r=30, t=40, b=20),
            )
            st.plotly_chart(fig_wf, width="stretch")

        st.divider()
        st.subheader("B. Live 'What-If' Market Bias Simulator")
        st.caption(
            "Adjust behavioral, microstructure, and price dynamics below to observe how the trained ML model "
            "adjusts raw crowd probabilities in real time."
        )

        sim_c1, sim_c2, sim_c3 = st.columns(3)
        with sim_c1:
            sim_prob_24h = st.slider("Crowd Implied Prob at T-24h", 0.02, 0.98, 0.65, 0.01)
            sim_mom_24h = st.slider("24h Price Momentum (prob_24h - prob_48h)", -0.40, 0.40, 0.12, 0.01)
            sim_mom_48h = st.slider("48h Price Momentum (prob_24h - prob_72h)", -0.50, 0.50, 0.18, 0.01)
        with sim_c2:
            sim_vol_24h = st.slider("24h Rolling Hourly Volatility", 0.000, 0.150, 0.035, 0.002)
            sim_shocks = st.slider("Pre-Cutoff Shock Events (|dp| >= 0.10)", 0, 12, 2, 1)
            sim_autocorr = st.slider("Return Lag-1 Autocorrelation (Herding > 0)", -0.80, 0.80, 0.25, 0.05)
        with sim_c3:
            sim_volume = st.slider("Total Market Volume (USD)", 5000, 2_000_000, 75_000, 5000)
            sim_liquidity = st.slider("Market Liquidity / Depth (USD)", 500, 500_000, 25_000, 1000)
            sim_duration = st.slider("Active Duration Before Cutoff (Hours)", 48, 720, 240, 12)

        sim_prob_48h = float(np.clip(sim_prob_24h - sim_mom_24h, 0.0, 1.0))
        sim_prob_72h = float(np.clip(sim_prob_24h - sim_mom_48h, 0.0, 1.0))
        clipped_sim_p24 = float(np.clip(sim_prob_24h, 1e-4, 1.0 - 1e-4))
        sim_logit_p24 = float(np.log(clipped_sim_p24 / (1.0 - clipped_sim_p24)))
        sim_entropy = float(
            -(np.clip(sim_prob_24h, 1e-6, 1 - 1e-6) * np.log2(np.clip(sim_prob_24h, 1e-6, 1 - 1e-6))
              + (1 - np.clip(sim_prob_24h, 1e-6, 1 - 1e-6)) * np.log2(1 - np.clip(sim_prob_24h, 1e-6, 1 - 1e-6)))
        )
        sim_input = pd.DataFrame(
            [
                {
                    "prob_24h": sim_prob_24h,
                    "logit_prob_24h": sim_logit_p24,
                    "prob_48h": sim_prob_48h,
                    "prob_72h": sim_prob_72h,
                    "momentum_24h": sim_mom_24h,
                    "momentum_48h": sim_mom_48h,
                    "abs_momentum_24h": abs(sim_mom_24h),
                    "volatility_24h": sim_vol_24h,
                    "volatility_72h": sim_vol_24h * 0.90,
                    "volatility_overall": sim_vol_24h * 0.85,
                    "max_hourly_jump": max(0.10 if sim_shocks > 0 else 0.02, sim_vol_24h * 2.5),
                    "shock_count": sim_shocks,
                    "late_shock_flag": 1 if sim_shocks > 0 and abs(sim_mom_24h) >= 0.08 else 0,
                    "return_autocorr_lag1": sim_autocorr,
                    "distance_from_50": abs(sim_prob_24h - 0.5),
                    "prob_entropy": sim_entropy,
                    "log_volume": float(np.log1p(sim_volume)),
                    "log_liquidity": float(np.log1p(sim_liquidity)),
                    "volume_to_liquidity_ratio": float(sim_volume / max(sim_liquidity, 1.0)),
                    "duration_hours": float(sim_duration),
                }
            ]
        )[feature_cols]

        sim_ml_prob = float(np.clip(best_model.predict_proba(sim_input)[0, 1], 0.0, 1.0))
        sim_diff = sim_ml_prob - sim_prob_24h

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            render_kpi_card("Simulated Crowd Price", f"{100.0 * sim_prob_24h:.1f}%", "Naive T-24h implied odds", good=False)
        with sc2:
            render_kpi_card(
                f"ML Bias-Corrected Odds ({best_model_name})",
                f"{100.0 * sim_ml_prob:.1f}%",
                f"Model Bias Correction: {sim_diff * 100.0:+.2f} pp",
                good=True,
            )
        with sc3:
            regime = "Overheated / Mean-Reversion Discount" if sim_diff < -0.01 else ("Underreaction / Momentum Boost" if sim_diff > 0.01 else "Fairly Calibrated Crowd")
            render_kpi_card("Detected Behavioral Regime", f"{sim_diff * 100.0:+.2f} pp", regime, good=True)

    # =========================================================================
    # TAB 4: STATISTICAL & FORENSIC DIAGNOSTICS
    # =========================================================================
    with tab4:
        st.markdown(
            '<div class="section-note"><strong>Statistical &amp; Forensic Diagnostics:</strong> Evaluates market efficiency '
            'along three pillars: (1) decile probability calibration, (2) empirical post-shock overreaction / mean-reversion, '
            'and (3) Benford\'s Law forensic anomaly testing on market dollar volumes.</div>',
            unsafe_allow_html=True,
        )

        # 1. Calibration Curve
        st.subheader("1. Probability Calibration Curve (Crowd vs. ML Model)")
        n_bins = st.slider("Calibration Bins (Quantiles)", 5, 15, 10, 1)
        y_test = test_preds_df["actual_outcome"].to_numpy()
        frac_c, pred_c = calibration_curve(y_test, np.clip(test_preds_df["crowd_prob"], 0, 1), n_bins=n_bins, strategy="quantile")
        frac_m, pred_m = calibration_curve(y_test, np.clip(test_preds_df["ml_prob"], 0, 1), n_bins=n_bins, strategy="quantile")

        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration (y=x)", line=dict(color="#1e293b", dash="dash")))
        fig_cal.add_trace(go.Scatter(x=pred_c, y=frac_c, mode="lines+markers", name="Crowd Baseline (prob_24h)", line=dict(color="#64748b", width=2.5), marker=dict(size=8)))
        fig_cal.add_trace(go.Scatter(x=pred_m, y=frac_m, mode="lines+markers", name=f"{best_model_name} (Calibrated)", line=dict(color="#059669", width=3), marker=dict(size=9, symbol="square")))
        fig_cal.update_layout(
            xaxis_title="Predicted Probability Bin Mean",
            yaxis_title="Observed Positive Resolution Frequency",
            height=380,
            template="plotly_white",
            margin=dict(l=10, r=10, t=25, b=20),
        )
        st.plotly_chart(fig_cal, width="stretch")

        st.divider()

        # 2. Post-Shock Mean-Reversion Analysis
        st.subheader("2. Pre-Cutoff Post-Shock Mean-Reversion Analysis (|dp| >= 0.10)")
        reversion_summary, shock_events = compute_post_shock_reversion(shock_threshold=0.10, cutoff_hours=24)
        if not reversion_summary.empty:
            h24 = shock_events["h_24"].dropna()
            t_stat, p_rev = stats.ttest_1samp(h24, 0.0) if len(h24) > 2 else (0.0, 1.0)
            rev_c1, rev_c2, rev_c3 = st.columns(3)
            with rev_c1:
                render_kpi_card("Independent Shock Events", f"{len(shock_events):,}", "De-clustered pre-cutoff |dp| >= 0.10", good=True)
            with rev_c2:
                mean_24 = float(h24.mean()) * 100.0
                render_kpi_card(
                    "Mean +24h Post-Shock Drift",
                    f"{mean_24:+.2f} pp",
                    "Negative = Crowd Overreaction (Mean-Reversion)" if mean_24 < 0 else "Positive = Drift Continuation",
                    good=mean_24 < 0,
                )
            with rev_c3:
                render_kpi_card("One-Sample t-Test p-value", f"{p_rev:.4f}", f"t-stat = {t_stat:.2f}", good=p_rev < 0.05)

            fig_rev = go.Figure()
            palette = {"All Shocks": "#0f172a", "Positive Shock (Up)": "#dc2626", "Negative Shock (Down)": "#2563eb"}
            for grp_name in ["All Shocks", "Positive Shock (Up)", "Negative Shock (Down)"]:
                sub = reversion_summary[reversion_summary["Group"] == grp_name]
                if sub.empty:
                    continue
                fig_rev.add_trace(
                    go.Scatter(
                        x=sub["Horizon (h)"],
                        y=sub["Mean Directional Drift"] * 100.0,
                        error_y=dict(type="data", array=(1.96 * sub["SE"] * 100.0).tolist(), visible=True),
                        mode="lines+markers",
                        name=f"{grp_name} (n={int(sub['N'].iloc[0])})",
                        line=dict(color=palette[grp_name], width=2.8 if grp_name == "All Shocks" else 2.0),
                    )
                )
            fig_rev.add_hline(y=0.0, line_dash="dash", line_color="#64748b")
            fig_rev.update_layout(
                title="Post-Shock Cumulative Directional Probability Drift (±95% CI, Pre-Cutoff)",
                xaxis_title="Hours After Shock Event (+h)",
                yaxis_title="Directional Drift (pp relative to shock)",
                height=380,
                template="plotly_white",
                margin=dict(l=10, r=10, t=40, b=20),
            )
            st.plotly_chart(fig_rev, width="stretch")
        else:
            st.info("Insufficient pre-cutoff shock events (>= 0.10) across the dataset to compute reversion trajectories.")

        st.divider()

        # 3. Benford's Law Volume Forensic Check
        st.subheader("3. Forensic Volume Integrity: Benford's Law First-Digit Anomaly Check")
        benford_scope = st.radio(
            "Volume Sample Scope",
            options=["All Scraped Markets (Vol >= $5,000)", "Full Decade Band ($10,000 - $999,999)"],
            horizontal=True,
        )
        if "Full Decade" in benford_scope:
            vol_series = markets_df.loc[
                (markets_df["volume_usd"] >= 10_000) & (markets_df["volume_usd"] < 1_000_000),
                "volume_usd",
            ]
        else:
            vol_series = markets_df["volume_usd"]
        benford_df, benford_stats = compute_benford_diagnostics(vol_series)
        st.caption(
            "Forensic Note: Filtering markets at `volume_usd >= $5,000` naturally induces left-truncation uplift on "
            "leading digits 5-9; inspect the `$10,000-$999,999` full-decade band to isolate order-of-magnitude clustering."
        )

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            render_kpi_card("Sampled Markets Tested", f"{benford_stats['n']:,}", "All markets with volume > $0", good=True)
        with b2:
            render_kpi_card("Chi-Square Statistic", f"{benford_stats['chi2']:.2f}", f"p-value = {benford_stats['p_value']:.4f}", good=benford_stats["p_value"] > 0.05)
        with b3:
            mad_val = benford_stats["mad"]
            mad_grade = "Close Conformity" if mad_val < 0.006 else ("Acceptable" if mad_val < 0.012 else ("Marginal" if mad_val < 0.015 else "Nonconformity"))
            render_kpi_card("Mean Absolute Deviation", f"{mad_val:.4f}", mad_grade, good=mad_val < 0.015)
        with b4:
            flagged = int((benford_df["Z-Score"].abs() > 1.96).sum())
            render_kpi_card("Anomalous Leading Digits", f"{flagged} / 9", "Digits exceeding |Z| > 1.96", good=flagged == 0)

        col_b1, col_b2 = st.columns([1.15, 1.0])
        with col_b1:
            fig_ben = go.Figure()
            fig_ben.add_trace(
                go.Bar(
                    x=benford_df["Leading Digit"],
                    y=benford_df["Observed %"],
                    name="Observed Polymarket Volume %",
                    marker_color=["#dc2626" if abs(z) > 1.96 else "#3b82f6" for z in benford_df["Z-Score"]],
                )
            )
            fig_ben.add_trace(
                go.Scatter(
                    x=benford_df["Leading Digit"],
                    y=benford_df["Benford Expected %"],
                    mode="lines+markers",
                    name="Benford's Law Theoretical %",
                    line=dict(color="#0f172a", width=3),
                    marker=dict(size=8),
                )
            )
            fig_ben.update_layout(
                title="Leading Digit Distribution: Observed Volume vs. Benford's Law",
                xaxis=dict(title="Leading Digit (1-9)", tickmode="linear", dtick=1),
                yaxis_title="Frequency (%)",
                height=360,
                template="plotly_white",
                margin=dict(l=10, r=10, t=40, b=20),
            )
            st.plotly_chart(fig_ben, width="stretch")

        with col_b2:
            st.markdown("**Benford Z-Score Forensic Table (α = 0.05 Threshold: |Z| > 1.96)**")
            st.dataframe(
                benford_df.style.format(
                    {
                        "Observed %": "{:.2f}%",
                        "Benford Expected %": "{:.2f}%",
                        "Deviation (pp)": "{:+.2f}",
                        "Z-Score": "{:+.2f}",
                    }
                ).map(
                    lambda v: "background-color: #fee2e2; color: #991b1b; font-weight: bold;"
                    if isinstance(v, str) and "Anomaly" in v
                    else "",
                    subset=["Status (|Z| > 1.96)"],
                ),
                width="stretch",
                hide_index=True,
                height=360,
            )


if __name__ == "__main__":
    main()
