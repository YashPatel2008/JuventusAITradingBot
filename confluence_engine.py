from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from gemini_client import analyze_market_with_gemini
from indicators import compute_indicators

logger = logging.getLogger("trading_bot")


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, value))


def _extract_ai_bias(summary: str) -> float:
    if not summary:
        return 0.0

    match = re.search(r"\*\*Directional Bias\*\*:\s*(Bullish|Bearish|Neutral)", summary, flags=re.IGNORECASE)
    if not match:
        return 0.0

    bias = match.group(1).lower()
    if bias == "bullish":
        return 1.0
    if bias == "bearish":
        return -1.0
    return 0.0


def _extract_ai_confidence(summary: str) -> float:
    if not summary:
        return 0.0

    match = re.search(r"\*\*Confidence Score\*\*:\s*(\d+(?:\.\d+)?)%", summary, flags=re.IGNORECASE)
    if not match:
        return 0.0
    try:
        return float(match.group(1)) / 100.0
    except ValueError:
        return 0.0


def snapshot_from_rows(latest: pd.Series, previous: pd.Series) -> List[Dict[str, Any]]:
    close = float(latest["close"])
    return [{
        "close": round(close, 4),
        "prev_close": round(float(previous.get("close", close)), 4),
        "ema_12": round(float(latest.get("ema_12", close)), 4),
        "ema_26": round(float(latest.get("ema_26", close)), 4),
        "ema_200": round(float(latest.get("ema_200", close)), 4),
        "rsi_14": round(float(latest.get("rsi_14", 50.0)), 4),
        "macd": round(float(latest.get("macd", 0.0)), 4),
        "signal": round(float(latest.get("signal", 0.0)), 4),
        "atr": round(float(latest.get("atr", 0.0) or 0.0), 4),
        "vwap": round(float(latest.get("vwap", close)), 4),
        "volume": round(float(latest.get("volume", 0.0)), 4),
        "volume_ma_20": round(float(latest.get("volume_ma_20", latest.get("volume", 0.0))), 4),
    }]


def score_row(latest: pd.Series, previous: pd.Series) -> float:
    close = float(latest["close"])
    prev_close = float(previous["close"])
    ema_200 = float(latest.get("ema_200", close))
    ema_12 = float(latest.get("ema_12", close))
    ema_26 = float(latest.get("ema_26", close))
    rsi = float(latest.get("rsi_14", 50.0))
    macd = float(latest.get("macd", 0.0))
    signal = float(latest.get("signal", 0.0))
    vwap = float(latest.get("vwap", close))
    volume = float(latest.get("volume", 0.0))
    volume_ma = float(latest.get("volume_ma_20", volume))

    trend_bull = close > ema_200 and ema_12 > ema_26 and close > prev_close and macd > signal and rsi >= 55
    trend_bear = close < ema_200 and ema_12 < ema_26 and close < prev_close and macd < signal and rsi <= 45

    if trend_bull and close > vwap and volume > volume_ma * 1.5:
        base_score = 0.92
    elif trend_bear and close < vwap and volume > volume_ma * 1.5:
        base_score = 0.08
    elif trend_bull:
        base_score = 0.8
    elif trend_bear:
        base_score = 0.2
    else:
        base_score = 0.5
    return float(_bounded(base_score))


def score_confluence(df: pd.DataFrame) -> float:
    if df is None or df.empty:
        return 0.5

    needed = {"ema_12", "ema_26", "ema_200", "rsi_14", "macd", "signal"}
    data = df if needed.issubset(set(df.columns)) else compute_indicators(df)
    if data.empty:
        return 0.5

    latest = data.iloc[-1]
    previous = data.iloc[-2] if len(data) > 1 else latest
    return score_row(latest, previous)


def ai_allows_long(snapshot: List[Dict[str, Any]], config: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
    cfg = config or {}
    min_conf = float(cfg.get("AI_MIN_CONFIDENCE", 0.7))
    try:
        summary = analyze_market_with_gemini(
            snapshot,
            api_key=cfg.get("GEMINI_API_KEY"),
            model=cfg.get("GEMINI_MODEL"),
        )
    except Exception as exc:
        logger.info("AI veto skipped after error: %s", exc)
        return True, "ai unavailable"

    if not summary:
        return True, "ai unavailable"

    bias = _extract_ai_bias(summary)
    confidence = _extract_ai_confidence(summary)
    if bias > 0 and confidence >= min_conf:
        return True, "bullish conf=%.2f" % confidence
    return False, "bias=%.1f conf=%.2f" % (bias, confidence)


def confluence_signal(df: pd.DataFrame, buy_threshold: float = 0.8, sell_threshold: float = 0.2) -> Dict[str, Any]:
    score = score_confluence(df)
    if score >= buy_threshold:
        return {"signal": "buy", "score": round(float(score), 4), "direction": "long"}
    if score <= sell_threshold:
        return {"signal": "sell", "score": round(float(score), 4), "direction": "short"}
    return {"signal": "hold", "score": round(float(score), 4), "direction": "neutral"}
