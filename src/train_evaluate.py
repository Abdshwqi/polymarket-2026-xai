"""ML Model Training, Hyperparameter Tuning, Benchmarking & SHAP Explainability.

Trains and tunes four binary classification pipelines (Logistic Regression,
Random Forest, XGBoost, and LightGBM) using 5-fold Stratified Cross-Validation
optimizing Brier Score on strictly pre-cutoff features, benchmarks them against
the raw Polymarket crowd implied probability (`prob_24h`), and exports SHAP
explanations, comparison charts, test predictions, and the best model artifact.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_cache"))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from feature_engineering import FEATURE_COLUMNS

warnings.filterwarnings("ignore", category=UserWarning)

DEFAULT_FEATURES_PATH = Path("data/ml_features_2026.parquet")
DEFAULT_MODELS_DIR = Path("models")
DEFAULT_ASSETS_DIR = Path("assets")
DEFAULT_DATA_DIR = Path("data")

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "prob_24h": "Crowd Implied Prob (T-24h)",
    "logit_prob_24h": "Logit Crowd Prob (T-24h)",
    "prob_48h": "Implied Prob (T-48h)",
    "prob_72h": "Implied Prob (T-72h)",
    "momentum_24h": "24h Price Momentum",
    "momentum_48h": "48h Price Momentum",
    "abs_momentum_24h": "Abs 24h Momentum",
    "volatility_24h": "24h Rolling Volatility",
    "volatility_72h": "72h Rolling Volatility",
    "volatility_overall": "Overall Hourly Volatility",
    "max_hourly_jump": "Max Single-Hour Jump",
    "shock_count": "Price Shock Count (|dp|>=0.10)",
    "late_shock_flag": "Late 24h Shock Indicator",
    "return_autocorr_lag1": "Return Lag-1 Autocorrelation",
    "distance_from_50": "Distance from 50% Uncertainty",
    "prob_entropy": "Shannon Price Entropy",
    "log_volume": "Log Trading Volume (USD)",
    "log_liquidity": "Log Market Liquidity (USD)",
    "volume_to_liquidity_ratio": "Volume-to-Liquidity Ratio",
    "duration_hours": "Active Trading Duration (h)",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_evaluate")


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute Brier Score, ROC-AUC, Log-Loss, and Accuracy."""
    clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    preds = (clipped >= 0.5).astype(int)
    return {
        "Brier Score": float(brier_score_loss(y_true, clipped)),
        "ROC-AUC": float(roc_auc_score(y_true, clipped)),
        "Log-Loss": float(log_loss(y_true, clipped)),
        "Accuracy": float(accuracy_score(y_true, preds)),
    }


def _extract_positive_shap(raw_shap: Any) -> np.ndarray:
    """Normalize SHAP output across binary classifier return formats to (N, F)."""
    if isinstance(raw_shap, list):
        return np.asarray(raw_shap[-1], dtype=float)
    arr = np.asarray(raw_shap, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, -1]
    return arr


def _build_model_configs() -> dict[str, tuple[Pipeline, dict[str, list[Any]], int]]:
    """Define model pipelines and hyperparameter search spaces."""
    configs: dict[str, tuple[Pipeline, dict[str, list[Any]], int]] = {
        "Logistic Regression": (
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
                ]
            ),
            {
                "clf__C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
                "clf__l1_ratio": [0.0],
            },
            9,
        ),
        "Random Forest": (
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
                ]
            ),
            {
                "clf__n_estimators": [200, 350, 500],
                "clf__max_depth": [3, 4, 5, 6, 8],
                "clf__min_samples_leaf": [5, 10, 15, 25],
                "clf__max_features": ["sqrt", 0.5, 0.75],
            },
            18,
        ),
        "XGBoost": (
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "clf",
                        XGBClassifier(
                            objective="binary:logistic",
                            eval_metric="logloss",
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                            tree_method="hist",
                        ),
                    ),
                ]
            ),
            {
                "clf__n_estimators": [80, 150, 250],
                "clf__max_depth": [2, 3, 4],
                "clf__learning_rate": [0.02, 0.03, 0.05],
                "clf__subsample": [0.7, 0.85, 1.0],
                "clf__colsample_bytree": [0.7, 0.85, 1.0],
                "clf__min_child_weight": [5, 10, 20],
                "clf__reg_lambda": [2.0, 5.0, 15.0],
                "clf__reg_alpha": [0.0, 0.5, 2.0],
            },
            24,
        ),
        "LightGBM": (
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "clf",
                        LGBMClassifier(
                            objective="binary",
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                            verbose=-1,
                        ),
                    ),
                ]
            ),
            {
                "clf__n_estimators": [80, 150, 250],
                "clf__max_depth": [3, 4, 5, -1],
                "clf__num_leaves": [7, 15, 23],
                "clf__learning_rate": [0.02, 0.03, 0.05],
                "clf__min_child_samples": [15, 25, 40],
                "clf__subsample": [0.75, 0.9, 1.0],
                "clf__colsample_bytree": [0.75, 0.9, 1.0],
                "clf__reg_lambda": [2.0, 5.0, 15.0],
            },
            24,
        ),
    }
    return configs


def compute_shap_explanations(
    best_model_name: str,
    best_pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, float]:
    """Compute test-set SHAP values cleanly for linear or tree-based pipelines."""
    imputer = best_pipeline.named_steps["imputer"]
    X_train_imp = pd.DataFrame(imputer.transform(X_train), columns=feature_cols, index=X_train.index)
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=feature_cols, index=X_test.index)
    clf = best_pipeline.named_steps["clf"]

    if best_model_name == "Logistic Regression":
        scaler = best_pipeline.named_steps["scaler"]
        X_train_scaled = scaler.transform(X_train_imp)
        X_test_scaled = scaler.transform(X_test_imp)
        explainer = shap.LinearExplainer(clf, X_train_scaled)
        shap_vals = _extract_positive_shap(explainer.shap_values(X_test_scaled))
        base_val = float(np.ravel(explainer.expected_value)[-1])
        return shap_vals, base_val

    try:
        explainer = shap.TreeExplainer(clf)
        raw_vals = explainer.shap_values(X_test_imp)
        shap_vals = _extract_positive_shap(raw_vals)
        exp_val = explainer.expected_value
        base_val = float(exp_val[-1]) if isinstance(exp_val, (list, np.ndarray)) else float(exp_val)
        return shap_vals, base_val
    except Exception as exc:
        logger.warning("TreeExplainer fallback triggered (%s); using PermutationExplainer.", exc)
        bg = shap.sample(X_train_imp, min(100, len(X_train_imp)), random_state=RANDOM_STATE)
        explainer = shap.Explainer(lambda df: clf.predict_proba(df)[:, 1], bg)
        exp = explainer(X_test_imp)
        return np.asarray(exp.values, dtype=float), float(np.mean(exp.base_values))


def save_shap_summary_plot(
    shap_vals: np.ndarray,
    X_test_display: pd.DataFrame,
    best_model_name: str,
    output_path: Path,
) -> None:
    """Render publication-quality SHAP beeswarm + global importance chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cbd5e1"})

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left panel: Mean |SHAP| bar plot
    mean_abs = np.abs(shap_vals).mean(axis=0)
    order = np.argsort(mean_abs)
    top_idx = order[-15:]
    axes[0].barh(
        [X_test_display.columns[i] for i in top_idx],
        mean_abs[top_idx],
        color="#2563eb",
        alpha=0.88,
        edgecolor="#1e40af",
    )
    axes[0].set_title(f"Global Feature Importance ({best_model_name})", fontsize=12, fontweight="bold", pad=10)
    axes[0].set_xlabel("Mean |SHAP Value| (Feature Attribution)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Right panel: SHAP Beeswarm summary plot
    plt.sca(axes[1])
    shap.summary_plot(
        shap_vals,
        X_test_display,
        max_display=15,
        show=False,
        plot_size=None,
    )
    axes[1].set_title("SHAP Directionality: How Features Correct Market Biases", fontsize=12, fontweight="bold", pad=10)

    fig.suptitle(
        "Explainable AI (SHAP) — Polymarket 2026 Outcome Prediction & Bias Correction",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved SHAP summary plot to %s", output_path)


def save_model_comparison_plot(
    benchmark_df: pd.DataFrame,
    y_test: np.ndarray,
    prob_dict: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    """Render 2x2 benchmark figure comparing Brier, ROC-AUC, Log-Loss, and Calibration."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    models = benchmark_df["Model"].tolist()
    colors = ["#64748b" if "Crowd" in m else "#2563eb" for m in models]

    best_ml = benchmark_df[benchmark_df["Model"] != "Crowd Baseline (prob_24h)"].sort_values("Brier Score").iloc[0]["Model"]
    colors = [
        "#64748b" if "Crowd" in m else ("#059669" if m == best_ml else "#3b82f6")
        for m in models
    ]

    # Panel 1: Brier Score (lower is better)
    bars1 = axes[0, 0].barh(models, benchmark_df["Brier Score"], color=colors, alpha=0.9)
    axes[0, 0].set_title("Brier Score (Lower is Better)", fontweight="bold")
    axes[0, 0].set_xlabel("Brier Score")
    axes[0, 0].invert_yaxis()
    axes[0, 0].grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars1, benchmark_df["Brier Score"]):
        axes[0, 0].text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)
    axes[0, 0].set_xlim(0, max(benchmark_df["Brier Score"]) * 1.18)

    # Panel 2: ROC-AUC (higher is better)
    bars2 = axes[0, 1].barh(models, benchmark_df["ROC-AUC"], color=colors, alpha=0.9)
    axes[0, 1].set_title("ROC-AUC (Higher is Better)", fontweight="bold")
    axes[0, 1].set_xlabel("ROC-AUC")
    axes[0, 1].invert_yaxis()
    axes[0, 1].grid(axis="x", linestyle="--", alpha=0.4)
    min_auc = max(0.4, min(benchmark_df["ROC-AUC"]) - 0.05)
    axes[0, 1].set_xlim(min_auc, min(1.02, max(benchmark_df["ROC-AUC"]) + 0.05))
    for bar, val in zip(bars2, benchmark_df["ROC-AUC"]):
        axes[0, 1].text(val + 0.003, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)

    # Panel 3: Log-Loss (lower is better)
    bars3 = axes[1, 0].barh(models, benchmark_df["Log-Loss"], color=colors, alpha=0.9)
    axes[1, 0].set_title("Log-Loss (Lower is Better)", fontweight="bold")
    axes[1, 0].set_xlabel("Log-Loss")
    axes[1, 0].invert_yaxis()
    axes[1, 0].grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars3, benchmark_df["Log-Loss"]):
        axes[1, 0].text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)
    axes[1, 0].set_xlim(0, max(benchmark_df["Log-Loss"]) * 1.18)

    # Panel 4: Reliability / Calibration Curve (Crowd vs Best ML)
    axes[1, 1].plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
    for label, style, col in [
        ("Crowd Baseline (prob_24h)", "o--", "#64748b"),
        (best_ml, "s-", "#059669"),
    ]:
        y_p = np.clip(prob_dict[label], 0.0, 1.0)
        frac_pos, mean_pred = calibration_curve(y_test, y_p, n_bins=10, strategy="quantile")
        axes[1, 1].plot(mean_pred, frac_pos, style, color=col, lw=2, markersize=5, label=label)
    axes[1, 1].set_title("Probability Calibration Curve (Deciles)", fontweight="bold")
    axes[1, 1].set_xlabel("Mean Predicted Probability")
    axes[1, 1].set_ylabel("Empirical Outcome Frequency")
    axes[1, 1].legend(loc="upper left", fontsize=9)
    axes[1, 1].grid(True, linestyle="--", alpha=0.4)

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Polymarket 2026 Benchmark: Explainable ML Models vs. Human Crowd Baseline (T-24h)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved model comparison plot to %s", output_path)


def train_and_evaluate(
    features_path: Path = DEFAULT_FEATURES_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> pd.DataFrame:
    """Train, tune, benchmark, explain, and persist Polymarket outcome models."""
    if not features_path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {features_path}. Run src/feature_engineering.py first.")

    df = pd.read_parquet(features_path)
    missing_cols = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Feature dataset missing required columns: {missing_cols}")

    X = df[FEATURE_COLUMNS].copy()
    y = df["actual_outcome"].astype(int).to_numpy()

    idx_all = np.arange(len(df))
    idx_train, idx_test = train_test_split(
        idx_all,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]
    df_test = df.iloc[idx_test].copy().reset_index(drop=True)

    logger.info(
        "Stratified 80/20 split complete | Train: %d (pos=%.2f%%) | Test: %d (pos=%.2f%%)",
        len(X_train),
        100.0 * y_train.mean(),
        len(X_test),
        100.0 * y_test.mean(),
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    configs = _build_model_configs()

    results: list[dict[str, Any]] = []
    prob_dict: dict[str, np.ndarray] = {}
    fitted_models: dict[str, Pipeline] = {}
    best_params_map: dict[str, dict[str, Any]] = {}

    # 1. Raw Crowd Benchmark (prob_24h)
    crowd_test_probs = np.clip(df_test["prob_24h"].to_numpy(dtype=float), 0.0, 1.0)
    crowd_metrics = _compute_metrics(y_test, crowd_test_probs)
    prob_dict["Crowd Baseline (prob_24h)"] = crowd_test_probs
    results.append(
        {
            "Model": "Crowd Baseline (prob_24h)",
            "CV Brier Score": float(brier_score_loss(y_train, np.clip(X_train["prob_24h"].to_numpy(), 1e-6, 1.0 - 1e-6))),
            **crowd_metrics,
        }
    )

    # 2. Train & tune all 4 ML classifiers via 5-fold Stratified CV
    for model_name, (pipeline, param_grid, n_iter) in configs.items():
        logger.info("Tuning %s with %d-fold Stratified CV (optimizing neg_brier_score)...", model_name, CV_FOLDS)
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring="neg_brier_score",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=1 if model_name in {"XGBoost", "LightGBM"} else -1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_pipe: Pipeline = search.best_estimator_
        cv_brier = float(-search.best_score_)

        test_probs = np.clip(best_pipe.predict_proba(X_test)[:, 1], 0.0, 1.0)
        metrics = _compute_metrics(y_test, test_probs)

        fitted_models[model_name] = best_pipe
        prob_dict[model_name] = test_probs
        best_params_map[model_name] = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}

        results.append(
            {
                "Model": model_name,
                "CV Brier Score": cv_brier,
                **metrics,
            }
        )
        logger.info(
            "%s | CV Brier: %.4f | Test Brier: %.4f | ROC-AUC: %.4f | Log-Loss: %.4f | Acc: %.4f",
            model_name,
            cv_brier,
            metrics["Brier Score"],
            metrics["ROC-AUC"],
            metrics["Log-Loss"],
            metrics["Accuracy"],
        )

    benchmark_df = pd.DataFrame(results)
    ml_only = benchmark_df[benchmark_df["Model"] != "Crowd Baseline (prob_24h)"].sort_values(
        ["Brier Score", "ROC-AUC"], ascending=[True, False]
    )
    best_model_name = str(ml_only.iloc[0]["Model"])
    best_pipeline = fitted_models[best_model_name]

    logger.info("Best ML Model selected: %s (Test Brier=%.4f)", best_model_name, ml_only.iloc[0]["Brier Score"])

    # 3. Persist best model & benchmark artifacts
    models_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = models_dir / "best_model.pkl"
    joblib.dump(best_pipeline, best_model_path)
    logger.info("Saved best model pipeline to %s", best_model_path)

    # 4. Compute SHAP values on test set
    shap_vals, base_val = compute_shap_explanations(best_model_name, best_pipeline, X_train, X_test, FEATURE_COLUMNS)
    display_cols = [FEATURE_DISPLAY_NAMES.get(c, c) for c in FEATURE_COLUMNS]
    X_test_display = X_test.copy()
    X_test_display.columns = display_cols

    save_shap_summary_plot(shap_vals, X_test_display, best_model_name, assets_dir / "shap_summary.png")
    save_model_comparison_plot(benchmark_df, y_test, prob_dict, assets_dir / "model_comparison.png")

    # 5. Export test predictions and SHAP matrix for Streamlit dashboard
    test_preds_df = df_test.copy()
    test_preds_df["crowd_prob"] = prob_dict["Crowd Baseline (prob_24h)"]
    test_preds_df["pred_logistic_regression"] = prob_dict["Logistic Regression"]
    test_preds_df["pred_random_forest"] = prob_dict["Random Forest"]
    test_preds_df["pred_xgboost"] = prob_dict["XGBoost"]
    test_preds_df["pred_lightgbm"] = prob_dict["LightGBM"]
    test_preds_df["ml_prob"] = prob_dict[best_model_name]
    test_preds_df["best_model_name"] = best_model_name
    test_preds_df["prob_correction"] = test_preds_df["ml_prob"] - test_preds_df["crowd_prob"]
    test_preds_df.to_parquet(data_dir / "test_predictions.parquet", index=False)

    shap_df = pd.DataFrame(shap_vals, columns=[f"shap_{c}" for c in FEATURE_COLUMNS])
    shap_df["market_id"] = df_test["market_id"].values
    shap_df["shap_base_value"] = base_val
    shap_df.to_parquet(data_dir / "shap_values_test.parquet", index=False)

    benchmark_df.to_parquet(data_dir / "benchmark_metrics.parquet", index=False)

    metadata = {
        "best_model_name": best_model_name,
        "feature_columns": FEATURE_COLUMNS,
        "feature_display_names": FEATURE_DISPLAY_NAMES,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "positive_rate_test": float(y_test.mean()),
        "shap_base_value": base_val,
        "best_hyperparameters": best_params_map,
    }
    (models_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n" + "=" * 86)
    print("FINAL BENCHMARK TABLE: ML MODELS VS. POLYMARKET CROWD BASELINE (TEST SET)")
    print("=" * 86)
    print(benchmark_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("=" * 86 + "\n")

    return benchmark_df


def main() -> None:
    """CLI entrypoint for training and evaluation."""
    parser = argparse.ArgumentParser(description="Polymarket 2026 ML Training & XAI Evaluation")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    train_and_evaluate(
        features_path=args.features,
        models_dir=args.models_dir,
        assets_dir=args.assets_dir,
        data_dir=args.data_dir,
    )


if __name__ == "__main__":
    main()
