"""Automated Async ETL Pipeline for Polymarket 2026 Closed Binary Markets.

Fetches resolved binary (Yes/No) markets from Polymarket's Gamma API and their
complete hourly implied-probability time series from the CLOB API, then stores
relational Parquet tables and a human-readable Excel workbook.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

GAMMA_MARKETS_URL = "https://gamma-api.polymarket.com/markets"
GAMMA_KEYSET_URL = "https://gamma-api.polymarket.com/markets/keyset"
CLOB_HISTORY_URL = "https://clob.polymarket.com/prices-history"

DEFAULT_DATA_DIR = Path("data")
MARKETS_PARQUET = DEFAULT_DATA_DIR / "polymarket_markets_2026.parquet"
PRICES_PARQUET = DEFAULT_DATA_DIR / "polymarket_prices_2026.parquet"
EXCEL_EXPORT = DEFAULT_DATA_DIR / "polymarket_data_2026.xlsx"

MIN_VOLUME_USD = 5000.0
MIN_TARGET_MARKETS = 1000
MAX_TARGET_MARKETS = 1500
MAX_CONCURRENCY = 10
MAX_GAMMA_OFFSET = 2000
EXCEL_MAX_ROWS = 1_000_000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("data_pipeline")


@dataclass(frozen=True)
class ParsedMarket:
    """Normalized metadata for a single resolved binary Polymarket contract."""

    market_id: str
    question: str
    category: str
    yes_token_id: str
    no_token_id: str
    volume_usd: float
    liquidity_usd: float
    spread: float
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    closed_time: pd.Timestamp
    actual_outcome: int


def _parse_json_list(raw: Any) -> list[Any]:
    """Safely parse a JSON-encoded list field or return list as-is."""
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _parse_utc_timestamp(raw: Any) -> pd.Timestamp | None:
    """Parse Polymarket ISO/SQL timestamps into UTC pandas Timestamp."""
    if raw is None or raw == "":
        return None
    text = str(raw).strip()
    if text.endswith("+00:00:00"):
        text = text[:-3]
    elif text.endswith("+00"):
        text = f"{text}:00"
    try:
        ts = pd.to_datetime(text, utc=True)
        return None if pd.isna(ts) else ts
    except Exception:
        return None


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert numeric field safely to float."""
    if value is None or value == "":
        return default
    try:
        num = float(value)
        return num if pd.notna(num) else default
    except (TypeError, ValueError):
        return default


def _infer_category(market: dict[str, Any]) -> str:
    """Extract market category from Gamma metadata or infer domain from text."""
    events = market.get("events") or []
    ev0 = events[0] if isinstance(events, list) and events and isinstance(events[0], dict) else {}

    for candidate in (market.get("category"), ev0.get("category")):
        if candidate and str(candidate).strip().lower() not in {"none", "null", "other", ""}:
            return str(candidate).strip()

    text = " ".join(
        [
            str(market.get("question") or ""),
            str(market.get("slug") or ""),
            str(ev0.get("seriesSlug") or ""),
            str(ev0.get("slug") or ""),
        ]
    ).lower()

    keyword_rules: list[tuple[str, tuple[str, ...]]] = [
        ("Crypto", ("bitcoin", "btc", "ethereum", "eth", "solana", "sol", "crypto", "xrp", "doge", "token")),
        ("Tech & AI", ("claude", "gpt", "openai", "deepseek", "gemini", "llm", "ai ", "apple", "nvidia", "meta", "google", "microsoft", "tesla", "spacex", "tweet")),
        ("Finance & Macro", ("fed", "fomc", "cpi", "inflation", "gdp", "recession", "treasury", "yield", "s&p", "nasdaq", "oil", "gold", "xau", "xag", "stock", "close above", "rate cut")),
        ("Politics & Geopolitics", ("election", "president", "senate", "congress", "parliament", "knesset", "trump", "biden", "macron", "ceasefire", "ukraine", "russia", "israel", "iran", "china", "tariff", "minister", "annex")),
        ("Sports", ("win on 202", "vs.", "exact score", "nba", "nfl", "mlb", "nhl", "ufc", "atp", "wta", "serie a", "premier league", "champions league", "fifa", "fc ", "sc ", "match")),
        ("Science & Climate", ("temperature", "weather", "hurricane", "rhine", "river", "climate", "nasa", "earthquake")),
    ]
    for category, keywords in keyword_rules:
        if any(kw in text for kw in keywords):
            return category
    return "Culture & General"


def _extract_liquidity(market: dict[str, Any], volume_usd: float) -> float:
    """Extract USD liquidity with fallback to scaled event open interest.

    Polymarket often clears active CLOB resting liquidity (`liquidityNum`) upon
    market closure. Falling back to proportional event open interest preserves
    cross-market depth heterogeneity without introducing future outcome leakage.
    """
    for key in ("liquidityNum", "liquidity", "liquidityClob"):
        val = _safe_float(market.get(key), 0.0)
        if val > 0.0:
            return val

    events = market.get("events") or []
    ev0 = events[0] if isinstance(events, list) and events and isinstance(events[0], dict) else {}

    for key in ("liquidity", "liquidityClob"):
        val = _safe_float(ev0.get(key), 0.0)
        if val > 0.0:
            return val

    open_interest = _safe_float(ev0.get("openInterest"), 0.0)
    if open_interest > 0.0:
        ev_vol = _safe_float(ev0.get("volume"), 0.0)
        if ev_vol > 0.0 and volume_usd > 0.0:
            share = min(1.0, volume_usd / ev_vol)
            return max(open_interest * share, 1.0)
        return open_interest

    return 0.0


def parse_gamma_market(market: dict[str, Any], min_duration_hours: float = 72.0) -> ParsedMarket | None:
    """Validate and normalize a raw Gamma market record."""
    if not isinstance(market, dict):
        return None

    market_id = str(market.get("id") or "").strip()
    if not market_id:
        return None

    volume_usd = _safe_float(market.get("volumeNum") or market.get("volume"), 0.0)
    if volume_usd < MIN_VOLUME_USD:
        return None

    outcomes = [str(x).strip().lower() for x in _parse_json_list(market.get("outcomes"))]
    if outcomes != ["yes", "no"]:
        return None

    token_ids = [str(x).strip() for x in _parse_json_list(market.get("clobTokenIds"))]
    if len(token_ids) != 2 or not token_ids[0] or not token_ids[1]:
        return None

    prices = _parse_json_list(market.get("outcomePrices"))
    if len(prices) != 2:
        return None
    yes_price = _safe_float(prices[0], -1.0)
    no_price = _safe_float(prices[1], -1.0)
    if yes_price >= 0.95:
        actual_outcome = 1
    elif no_price >= 0.95:
        actual_outcome = 0
    else:
        return None

    start_ts = _parse_utc_timestamp(market.get("startDate"))
    end_ts = _parse_utc_timestamp(market.get("endDate"))
    closed_ts = _parse_utc_timestamp(market.get("closedTime")) or end_ts
    if start_ts is None or end_ts is None or closed_ts is None:
        return None

    if end_ts < pd.Timestamp("2026-01-01T00:00:00Z") or end_ts > pd.Timestamp("2026-12-31T23:59:59Z"):
        return None
    if closed_ts < pd.Timestamp("2026-01-01T00:00:00Z"):
        return None

    effective_close = min(end_ts, closed_ts)
    if (effective_close - start_ts).total_seconds() < min_duration_hours * 3600.0:
        return None

    liquidity_usd = _extract_liquidity(market, volume_usd)
    spread = _safe_float(market.get("spread"), 0.0)

    return ParsedMarket(
        market_id=market_id,
        question=str(market.get("question") or "").strip(),
        category=_infer_category(market),
        yes_token_id=token_ids[0],
        no_token_id=token_ids[1],
        volume_usd=volume_usd,
        liquidity_usd=liquidity_usd,
        spread=spread,
        start_date=start_ts,
        end_date=end_ts,
        closed_time=closed_ts,
        actual_outcome=actual_outcome,
    )


async def _get_json_with_retry(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any],
    retries: int = 4,
) -> Any:
    """Execute HTTP GET with exponential backoff for transient errors."""
    delay = 0.75
    for attempt in range(retries):
        try:
            resp = await client.get(url, params=params, timeout=25.0)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < retries - 1:
                await asyncio.sleep(delay)
                delay *= 2
                continue
            return None
        except (httpx.RequestError, ValueError):
            if attempt < retries - 1:
                await asyncio.sleep(delay)
                delay *= 2
                continue
            return None
    return None


async def fetch_gamma_markets(
    client: httpx.AsyncClient,
    target_candidates: int = 1800,
) -> list[ParsedMarket]:
    """Collect closed 2026 binary Yes/No markets from Gamma API.

    Primary pass queries `/markets` ordered by `endDate` descending via `offset`
    (sliding `end_date_max` if offset approaches Gamma's 2,000 limit). If needed,
    a secondary pass uses `/markets/keyset` to capture high-volume contracts across
    earlier months of 2026.
    """
    seen_ids: set[str] = set()
    parsed: list[ParsedMarket] = []

    end_date_max = "2026-12-01T23:59:59Z"
    min_iso = "2026-01-01T00:00:00Z"
    offset = 0
    window_slides = 0

    logger.info("Fetching 2026 closed markets from Gamma API (/markets)...")
    while len(parsed) < target_candidates:
        if offset >= MAX_GAMMA_OFFSET:
            if not parsed or window_slides >= 4:
                break
            earliest_end = min(m.end_date for m in parsed)
            next_max = (earliest_end - pd.Timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
            if next_max <= min_iso or next_max >= end_date_max:
                break
            end_date_max = next_max
            offset = 0
            window_slides += 1
            logger.info("Sliding end_date_max cursor to %s (collected=%d)", end_date_max, len(parsed))

        params = {
            "closed": "true",
            "order": "endDate",
            "ascending": "false",
            "limit": 100,
            "offset": offset,
            "end_date_min": min_iso,
            "end_date_max": end_date_max,
            "volume_num_min": int(MIN_VOLUME_USD),
        }
        payload = await _get_json_with_retry(client, GAMMA_MARKETS_URL, params, retries=3)
        if not isinstance(payload, list) or not payload:
            logger.info("Gamma /markets pagination stopped at offset=%d (collected=%d)", offset, len(parsed))
            break

        stop_2025 = False
        for raw_m in payload:
            raw_end = _parse_utc_timestamp(raw_m.get("endDate")) if isinstance(raw_m, dict) else None
            if raw_end is not None and raw_end < pd.Timestamp(min_iso):
                stop_2025 = True
                break
            pm = parse_gamma_market(raw_m)
            if pm and pm.market_id not in seen_ids:
                seen_ids.add(pm.market_id)
                parsed.append(pm)

        if stop_2025 or len(payload) < 100:
            break
        offset += 100

    # Secondary pass via /markets/keyset for broad Jan-Oct 2026 historical coverage
    if len(parsed) < target_candidates:
        logger.info("Enriching earlier 2026 months via Gamma /markets/keyset (current=%d)...", len(parsed))
        cursor: str | None = None
        for _ in range(45):
            if len(parsed) >= target_candidates:
                break
            ks_params: dict[str, Any] = {
                "closed": "true",
                "limit": 100,
                "end_date_min": min_iso,
                "end_date_max": "2026-11-15T00:00:00Z",
            }
            if cursor:
                ks_params["after_cursor"] = cursor
            payload = await _get_json_with_retry(client, GAMMA_KEYSET_URL, ks_params, retries=3)
            if not isinstance(payload, dict):
                break
            markets_batch = payload.get("markets") or []
            if not markets_batch:
                break
            for raw_m in markets_batch:
                pm = parse_gamma_market(raw_m)
                if pm and pm.market_id not in seen_ids:
                    seen_ids.add(pm.market_id)
                    parsed.append(pm)
            cursor = payload.get("next_cursor")
            if not cursor:
                break

    logger.info("Total candidate binary markets collected from Gamma API: %d", len(parsed))
    return parsed


async def _fetch_clob_chunk(
    client: httpx.AsyncClient,
    token_id: str,
    start_ts: int,
    end_ts: int,
) -> list[dict[str, Any]]:
    """Fetch a bounded startTs-endTs slice from Polymarket CLOB prices-history."""
    payload = await _get_json_with_retry(
        client,
        CLOB_HISTORY_URL,
        {"market": token_id, "startTs": start_ts, "endTs": end_ts, "fidelity": 60},
        retries=3,
    )
    if isinstance(payload, dict) and isinstance(payload.get("history"), list):
        return payload["history"]
    return []


async def fetch_market_price_history(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    market: ParsedMarket,
) -> tuple[ParsedMarket, list[dict[str, Any]]]:
    """Fetch complete hourly CLOB price history for a single market.

    First queries `interval=max&fidelity=60` per specification. For older 2026
    contracts whose history falls outside the rolling 30-day `interval=max`
    window, automatically backfills 7-day `startTs`/`endTs` windows up to close.
    """
    async with semaphore:
        payload = await _get_json_with_retry(
            client,
            CLOB_HISTORY_URL,
            {"market": market.yes_token_id, "interval": "max", "fidelity": 60},
            retries=3,
        )
        history = payload.get("history", []) if isinstance(payload, dict) else []

        if len(history) < 72:
            close_epoch = int(min(market.closed_time, market.end_date).timestamp())
            start_epoch = int(market.start_date.timestamp())
            lookback_start = max(start_epoch, close_epoch - 42 * 86400)
            if close_epoch - lookback_start >= 72 * 3600:
                merged: dict[int, float] = {
                    int(pt["t"]): float(pt["p"])
                    for pt in history
                    if isinstance(pt, dict) and "t" in pt and "p" in pt
                }
                chunk_end = close_epoch
                step_sec = 7 * 86400
                while chunk_end > lookback_start:
                    chunk_start = max(lookback_start, chunk_end - step_sec)
                    chunk = await _fetch_clob_chunk(client, market.yes_token_id, chunk_start, chunk_end)
                    for pt in chunk:
                        if isinstance(pt, dict) and "t" in pt and "p" in pt:
                            merged[int(pt["t"])] = float(pt["p"])
                    chunk_end = chunk_start
                if merged:
                    history = [{"t": t, "p": p} for t, p in sorted(merged.items())]

        return market, history


async def run_pipeline(target_markets: int = 1400, output_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Run full async Polymarket ETL pipeline and persist Parquet + Excel outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target_markets = max(MIN_TARGET_MARKETS, min(MAX_TARGET_MARKETS, target_markets))

    limits = httpx.Limits(max_connections=25, max_keepalive_connections=15)
    headers = {"User-Agent": "Polymarket-XAI-Research/1.0"}
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

    async with httpx.AsyncClient(limits=limits, headers=headers) as client:
        candidates = await fetch_gamma_markets(client, target_candidates=target_markets + 400)
        if not candidates:
            raise RuntimeError("No candidate 2026 binary markets retrieved from Gamma API.")

        logger.info("Fetching hourly CLOB price histories for %d candidates (Semaphore=%d)...", len(candidates), MAX_CONCURRENCY)

        valid_markets: list[ParsedMarket] = []
        price_records: list[dict[str, Any]] = []

        batch_size = 100
        for i in range(0, len(candidates), batch_size):
            if len(valid_markets) >= target_markets:
                break
            batch = candidates[i : i + batch_size]
            tasks = [fetch_market_price_history(client, semaphore, m) for m in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for res in results:
                if isinstance(res, Exception):
                    continue
                market, history = res
                if not history or len(history) < 24:
                    continue

                seen_ts: set[int] = set()
                mkt_prices: list[dict[str, Any]] = []
                for pt in history:
                    try:
                        ts_int = int(pt["t"])
                        prob = float(pt["p"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if ts_int in seen_ts:
                        continue
                    seen_ts.add(ts_int)
                    prob = max(0.0, min(1.0, prob))
                    mkt_prices.append(
                        {
                            "market_id": market.market_id,
                            "timestamp": datetime.fromtimestamp(ts_int, tz=timezone.utc),
                            "probability": prob,
                        }
                    )

                if len(mkt_prices) < 24:
                    continue
                mkt_prices.sort(key=lambda r: r["timestamp"])
                span_hours = (mkt_prices[-1]["timestamp"] - mkt_prices[0]["timestamp"]).total_seconds() / 3600.0
                if span_hours < 72.0:
                    continue

                valid_markets.append(market)
                price_records.extend(mkt_prices)
                if len(valid_markets) >= target_markets:
                    break

            logger.info(
                "Progress: processed %d/%d candidates | valid markets with >=72h CLOB data: %d",
                min(i + batch_size, len(candidates)),
                len(candidates),
                len(valid_markets),
            )

    if not valid_markets:
        raise RuntimeError("No markets survived CLOB price history validation.")

    markets_df = pd.DataFrame(
        [
            {
                "market_id": m.market_id,
                "question": m.question,
                "category": m.category,
                "yes_token_id": m.yes_token_id,
                "no_token_id": m.no_token_id,
                "volume_usd": m.volume_usd,
                "liquidity_usd": m.liquidity_usd,
                "spread": m.spread,
                "start_date": m.start_date,
                "end_date": m.end_date,
                "closed_time": m.closed_time,
                "actual_outcome": int(m.actual_outcome),
            }
            for m in valid_markets
        ]
    ).drop_duplicates(subset=["market_id"]).reset_index(drop=True)

    prices_df = (
        pd.DataFrame(price_records)
        .drop_duplicates(subset=["market_id", "timestamp"])
        .sort_values(["market_id", "timestamp"])
        .reset_index(drop=True)
    )
    prices_df["timestamp"] = pd.to_datetime(prices_df["timestamp"], utc=True)

    markets_path = output_dir / "polymarket_markets_2026.parquet"
    prices_path = output_dir / "polymarket_prices_2026.parquet"
    excel_path = output_dir / "polymarket_data_2026.xlsx"

    markets_df.to_parquet(markets_path, index=False)
    prices_df.to_parquet(prices_path, index=False)
    logger.info("Saved %s (%d rows) and %s (%d rows).", markets_path, len(markets_df), prices_path, len(prices_df))

    # Export Excel workbook with timezone-naive timestamps
    markets_xl = markets_df.copy()
    for col in ("start_date", "end_date", "closed_time"):
        markets_xl[col] = pd.to_datetime(markets_xl[col], utc=True).dt.tz_localize(None)

    prices_xl = prices_df.copy()
    prices_xl["timestamp"] = pd.to_datetime(prices_xl["timestamp"], utc=True).dt.tz_localize(None)

    logger.info("Exporting Excel workbook to %s...", excel_path)
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        markets_xl.to_excel(writer, sheet_name="Markets", index=False)
        if len(prices_xl) <= EXCEL_MAX_ROWS:
            prices_xl.to_excel(writer, sheet_name="Price_History", index=False)
        else:
            for idx, start in enumerate(range(0, len(prices_xl), EXCEL_MAX_ROWS), start=1):
                chunk = prices_xl.iloc[start : start + EXCEL_MAX_ROWS]
                chunk.to_excel(writer, sheet_name=f"Price_History_{idx}", index=False)

    logger.info(
        "ETL complete | Markets: %d | Positive outcomes: %.1f%% | Date range: %s to %s",
        len(markets_df),
        100.0 * markets_df["actual_outcome"].mean(),
        markets_df["end_date"].min().strftime("%Y-%m-%d"),
        markets_df["end_date"].max().strftime("%Y-%m-%d"),
    )


def main() -> None:
    """CLI entrypoint for automated Polymarket ETL."""
    parser = argparse.ArgumentParser(description="Polymarket 2026 Automated ETL Pipeline")
    parser.add_argument("--target-markets", type=int, default=1400, help="Target number of valid markets (1000-1500).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_DIR, help="Output directory for data files.")
    args = parser.parse_args()
    asyncio.run(run_pipeline(target_markets=args.target_markets, output_dir=args.output_dir))


if __name__ == "__main__":
    main()
