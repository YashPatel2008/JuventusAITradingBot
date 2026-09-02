from __future__ import annotations

import math
from typing import Dict, List

import pandas as pd

from indicators import compute_indicators
from patterns import detect_patterns


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, value))


def score_confluence(df: pd.DataFrame) -> float:
    if df is None or df.empty:
        return 0.5

    data = compute_indicators(df)
    if data.empty:
        return 0.5

    latest = data.iloc[-1]
    previous = data.iloc[-2] if len(data) > 1 else latest
    close = float(latest["close"])
    prev_close = float(previous["close"])
    ema_200 = float(latest.get("ema_200", close))
    ema_12 = float(latest.get("ema_12", close))
    ema_26 = float(latest.get("ema_26", close))
    rsi = float(latest.get("rsi_14", 50.0))
    macd = float(latest.get("macd", 0.0))
    signal = float(latest.get("signal", 0.0))
    vwap = float(latest.get("vwap", close))
    bb_upper = float(latest.get("bb_upper", close))
    bb_lower = float(latest.get("bb_lower", close))
    volume_ma = float(latest.get("volume_ma_20", 0.0))
    volume = float(latest.get("volume", 0.0))

    trend_score = 0.5
    if close > ema_200 and ema_12 > ema_26:
        trend_score = 0.9
    elif close < ema_200 and ema_12 < ema_26:
        trend_score = 0.1
    elif close > ema_200:
        trend_score = 0.75
    elif close < ema_200:
        trend_score = 0.25

    level_score = 0.5
    if close > vwap and close > bb_lower:
        level_score = 0.85
    elif close < vwap and close < bb_upper:
        level_score = 0.15
    elif close <= bb_upper and close >= bb_lower:
        level_score = 0.7

    momentum_score = 0.5
    if 30 <= rsi <= 70:
        momentum_score = 0.6
    elif rsi < 35:
        momentum_score = 0.9
    elif rsi > 65:
        momentum_score = 0.1
    if macd > signal:
        momentum_score = max(momentum_score, 0.9)
    else:
        momentum_score = min(momentum_score, 0.2)

    volume_score = 0.5
    if volume_ma > 0 and volume > 1.8 * volume_ma:
        volume_score = 0.9
    elif volume_ma > 0 and volume < 0.65 * volume_ma:
        volume_score = 0.2

    pattern_signals = detect_patterns(data)
    pattern_score = 0.5
    if pattern_signals:
        last_signal = pattern_signals[-1]
        direction = last_signal.get("direction", "neutral")
        conf = float(last_signal.get("confidence", 0.0))
        if direction == "bullish":
            pattern_score = 0.5 + 0.5 * conf
        elif direction == "bearish":
            pattern_score = 0.5 - 0.5 * conf

    direction_bias = 0.0
    if close > prev_close and close > ema_200 and ema_12 > ema_26:
        direction_bias = 0.2
    elif close < prev_close and close < ema_200 and ema_12 < ema_26:
        direction_bias = -0.2

    score = 0.25 * trend_score + 0.2 * pattern_score + 0.2 * level_score + 0.2 * momentum_score + 0.15 * volume_score + direction_bias
    score = _bounded(score)

    if close > ema_200 and close > prev_close and rsi > 55:
        score = min(1.0, score + 0.08)
    elif close < ema_200 and close < prev_close and rsi < 45:
        score = max(0.0, score - 0.08)

    return float(score)


def confluence_signal(df: pd.DataFrame, buy_threshold: float = 0.78, sell_threshold: float = 0.58) -> Dict[str, float | str]:
    score = score_confluence(df)
    if score >= buy_threshold:
        return {"signal": "buy", "score": round(float(score), 4), "direction": "long"}
    if score <= sell_threshold:
        return {"signal": "sell", "score": round(float(score), 4), "direction": "short"}
    return {"signal": "hold", "score": round(float(score), 4), "direction": "neutral"}
