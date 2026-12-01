"""Leakage-Free Time-Series Feature Engineering for Polymarket 2026.

Computes behavioral, volatility, momentum, and market-microstructure features
strictly prior to `actual_close_ts - cutoff_hours` (default: 24 hours) so that
zero post-cutoff pricing information ever leaks into training or evaluation.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path("data")
DEFAULT_MARKETS_PATH = DEFAULT_DATA_DIR / "polymarket_markets_2026.parquet"
DEFAULT_PRICES_PATH = DEFAULT_DATA_DIR / "polymarket_prices_2026.parquet"
DEFAULT_OUTPUT_PATH = DEFAULT_DATA_DIR / "ml_features_2026.parquet"

CUTOFF_HOURS = 24
SHOCK_THRESHOLD = 0.10

FEATURE_COLUMNS: list[str] = [
    "prob_24h",
    "logit_prob_24h",
    "prob_48h",
    "prob_72h",
    "momentum_24h",
    "momentum_48h",
    "abs_momentum_24h",
    "volatility_24h",
    "volatility_72h",
    "volatility_overall",
    "max_hourly_jump",
    "shock_count",
    "late_shock_flag",
    "return_autocorr_lag1",
    "distance_from_50",
    "prob_entropy",
    "log_volume",
    "log_liquidity",
    "volume_to_liquidity_ratio",
    "duration_hours",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("feature_engineering")


def _binary_entropy(prob: float) -> float:
    """Compute binary Shannon entropy in bits for a probability in [0, 1]."""
    p = float(np.clip(prob, 1e-6, 1.0 - 1e-6))
    return float(-(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p)))


def _safe_lag1_autocorr(series: pd.Series) -> float:
    """Compute lag-1 autocorrelation safely, returning 0.0 for flat/short series."""
    clean = series.dropna()
    if len(clean) < 6:
        return 0.0
    if float(clean.std(ddof=1)) < 1e-9:
        return 0.0
    corr = clean.autocorr(lag=1)
    return 0.0 if pd.isna(corr) else float(np.clip(corr, -1.0, 1.0))


def _resample_pre_cutoff_hourly(
    pre_cutoff: pd.DataFrame,
    cutoff_ts: pd.Timestamp,
) -> pd.Series:
    """Build a leakage-free 1-hour regular price series ending at cutoff_ts.

    Uses forward-fill only (past values carried forward across quiet hours) and
    never backfills so no future observation is ever shifted backward.
    """
    ts_series = pre_cutoff.set_index("timestamp")["probability"].sort_index()
    ts_series = ts_series[~ts_series.index.duplicated(keep="last")]

    start_floor = ts_series.index.min().floor("1h")
    end_floor = cutoff_ts.floor("1h")
    if end_floor <= start_floor:
        return pd.Series(dtype=float)

    hourly_idx = pd.date_range(start=start_floor, end=end_floor, freq="1h", tz="UTC")
    combined_idx = ts_series.index.union(hourly_idx)
    reindexed = ts_series.reindex(combined_idx).sort_index().ffill()
    hourly = reindexed.loc[hourly_idx].dropna()
    return hourly


def extract_market_features(
    market_row: pd.Series,
    prices_mkt: pd.DataFrame,
    cutoff_hours: int = CUTOFF_HOURS,
) -> dict[str, Any] | None:
    """Extract leakage-free features for one market strictly before cutoff."""
    if prices_mkt.empty:
        return None

    prices_sorted = prices_mkt.sort_values("timestamp")
    actual_close_ts: pd.Timestamp = prices_sorted["timestamp"].max()
    cutoff_ts: pd.Timestamp = actual_close_ts - pd.Timedelta(hours=cutoff_hours)

    # Strict zero-leakage filter: drop every observation after T - 24h
    pre_cutoff = prices_sorted[prices_sorted["timestamp"] <= cutoff_ts]
    if len(pre_cutoff) < 24:
        return None

    first_obs_ts: pd.Timestamp = pre_cutoff["timestamp"].min()
    span_before_close_hours = (actual_close_ts - first_obs_ts).total_seconds() / 3600.0
    if span_before_close_hours < 70.0:
        return None

    # Regular 1-hour grid strictly <= cutoff_ts
    hourly = _resample_pre_cutoff_hourly(pre_cutoff, cutoff_ts)
    if len(hourly) < 48:
        return None

    # Reference timestamps relative to actual_close_ts
    t_24_grid = hourly.index[-1]
    t_48_target = t_24_grid - pd.Timedelta(hours=24)
    t_72_target = t_24_grid - pd.Timedelta(hours=48)

    if t_72_target < hourly.index.min():
        # Allow up to 2h boundary slack at T-72h when market started just after T-72h
        if (t_72_target - hourly.index.min()).total_seconds() > 2 * 3600:
            return None
        prob_72h = float(hourly.iloc[0])
    else:
        prob_72h = float(hourly.asof(t_72_target))

    prob_48h = float(hourly.asof(t_48_target)) if t_48_target >= hourly.index.min() else float(hourly.iloc[0])
    prob_24h = float(hourly.iloc[-1])

    if any(np.isnan(v) for v in (prob_24h, prob_48h, prob_72h)):
        return None

    clipped_p24 = float(np.clip(prob_24h, 1e-4, 1.0 - 1e-4))
    logit_prob_24h = float(np.log(clipped_p24 / (1.0 - clipped_p24)))

    # Price momentum
    momentum_24h = prob_24h - prob_48h
    momentum_48h = prob_24h - prob_72h
    abs_momentum_24h = abs(momentum_24h)

    # Hourly probability changes (returns in probability points)
    hourly_returns = hourly.diff().dropna()
    if len(hourly_returns) < 12:
        return None

    abs_returns = hourly_returns.abs()
    vol_24h = float(hourly_returns.iloc[-24:].std(ddof=1)) if len(hourly_returns) >= 24 else float(hourly_returns.std(ddof=1))
    vol_72h = float(hourly_returns.iloc[-72:].std(ddof=1)) if len(hourly_returns) >= 72 else float(hourly_returns.std(ddof=1))
    vol_overall = float(hourly_returns.std(ddof=1))

    vol_24h = 0.0 if np.isnan(vol_24h) else vol_24h
    vol_72h = 0.0 if np.isnan(vol_72h) else vol_72h
    vol_overall = 0.0 if np.isnan(vol_overall) else vol_overall

    max_hourly_jump = float(abs_returns.max())
    shock_count = int((abs_returns >= SHOCK_THRESHOLD).sum())
    late_shock_flag = int((abs_returns.iloc[-24:] >= SHOCK_THRESHOLD).any())

    # Behavioral herding (>0) vs mean-reversion (<0)
    return_autocorr_lag1 = _safe_lag1_autocorr(hourly_returns)
    distance_from_50 = abs(prob_24h - 0.5)
    prob_entropy = _binary_entropy(prob_24h)

    # Market microstructure
    volume_usd = max(float(market_row["volume_usd"]), 0.0)
    liquidity_usd = max(float(market_row["liquidity_usd"]), 0.0)
    log_volume = float(np.log1p(volume_usd))
    log_liquidity = float(np.log1p(liquidity_usd))
    volume_to_liquidity_ratio = float(volume_usd / max(liquidity_usd, 1.0))

    start_ts = pd.to_datetime(market_row["start_date"], utc=True) if pd.notna(market_row["start_date"]) else first_obs_ts
    effective_start = min(start_ts, first_obs_ts)
    duration_hours = max(float((cutoff_ts - effective_start).total_seconds() / 3600.0), 48.0)

    return {
        "market_id": str(market_row["market_id"]),
        "question": str(market_row["question"]),
        "category": str(market_row.get("category", "General")),
        "volume_usd": volume_usd,
        "liquidity_usd": liquidity_usd,
        "start_date": start_ts,
        "end_date": pd.to_datetime(market_row["end_date"], utc=True),
        "actual_close_ts": actual_close_ts,
        "cutoff_ts": cutoff_ts,
        "actual_outcome": int(market_row["actual_outcome"]),
        "prob_24h": prob_24h,
        "logit_prob_24h": logit_prob_24h,
        "prob_48h": prob_48h,
        "prob_72h": prob_72h,
        "momentum_24h": momentum_24h,
        "momentum_48h": momentum_48h,
        "abs_momentum_24h": abs_momentum_24h,
        "volatility_24h": vol_24h,
        "volatility_72h": vol_72h,
        "volatility_overall": vol_overall,
        "max_hourly_jump": max_hourly_jump,
        "shock_count": shock_count,
        "late_shock_flag": late_shock_flag,
        "return_autocorr_lag1": return_autocorr_lag1,
        "distance_from_50": distance_from_50,
        "prob_entropy": prob_entropy,
        "log_volume": log_volume,
        "log_liquidity": log_liquidity,
        "volume_to_liquidity_ratio": volume_to_liquidity_ratio,
        "duration_hours": duration_hours,
    }


def build_feature_dataset(
    markets_path: Path = DEFAULT_MARKETS_PATH,
    prices_path: Path = DEFAULT_PRICES_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    cutoff_hours: int = CUTOFF_HOURS,
) -> pd.DataFrame:
    """Run leakage-free feature extraction across all scraped markets."""
    if not markets_path.exists() or not prices_path.exists():
        raise FileNotFoundError(
            f"Missing input Parquet files: {markets_path} or {prices_path}. Run src/data_pipeline.py first."
        )

    markets_df = pd.read_parquet(markets_path)
    prices_df = pd.read_parquet(prices_path)

    markets_df["market_id"] = markets_df["market_id"].astype(str)
    prices_df["market_id"] = prices_df["market_id"].astype(str)
    prices_df["timestamp"] = pd.to_datetime(prices_df["timestamp"], utc=True)

    logger.info("Loaded %d markets and %d hourly price rows.", len(markets_df), len(prices_df))

    grouped_prices = dict(tuple(prices_df.groupby("market_id", sort=False)))
    feature_rows: list[dict[str, Any]] = []

    for _, m_row in markets_df.iterrows():
        mid = str(m_row["market_id"])
        p_mkt = grouped_prices.get(mid)
        if p_mkt is None:
            continue
        feats = extract_market_features(m_row, p_mkt, cutoff_hours=cutoff_hours)
        if feats is not None:
            feature_rows.append(feats)

    if not feature_rows:
        raise RuntimeError("Zero markets passed leakage-free feature extraction checks.")

    features_df = pd.DataFrame(feature_rows)

    # Assert strict zero-leakage invariant
    if not (features_df["cutoff_ts"] < features_df["actual_close_ts"]).all():
        raise AssertionError("Leakage invariant violated: cutoff_ts >= actual_close_ts detected.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(output_path, index=False)

    logger.info(
        "Saved %d feature-engineered markets to %s (positive class rate: %.2f%%).",
        len(features_df),
        output_path,
        100.0 * features_df["actual_outcome"].mean(),
    )
    return features_df


def main() -> None:
    """CLI entrypoint for leakage-free feature engineering."""
    parser = argparse.ArgumentParser(description="Polymarket 2026 Leakage-Free Feature Engineering")
    parser.add_argument("--markets", type=Path, default=DEFAULT_MARKETS_PATH)
    parser.add_argument("--prices", type=Path, default=DEFAULT_PRICES_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--cutoff-hours", type=int, default=CUTOFF_HOURS)
    args = parser.parse_args()

    build_feature_dataset(
        markets_path=args.markets,
        prices_path=args.prices,
        output_path=args.output,
        cutoff_hours=args.cutoff_hours,
    )


if __name__ == "__main__":
    main()
