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
    if close > ema_200:
        trend_score = 0.8
    elif close < ema_200:
        trend_score = 0.2

    level_score = 0.5
    if close > vwap:
        level_score = 0.75
    elif close < vwap:
        level_score = 0.25
    if close <= bb_upper and close >= bb_lower:
        level_score = max(level_score, 0.8)

    momentum_score = 0.5
    if rsi < 30:
        momentum_score = 0.8
    elif rsi > 70:
        momentum_score = 0.2
    elif rsi >= 50:
        momentum_score = 0.7
    if macd > signal:
        momentum_score = max(momentum_score, 0.85)
    else:
        momentum_score = min(momentum_score, 0.15)

    volume_score = 0.5
    if volume > 1.5 * volume_ma:
        volume_score = 0.8
    elif volume_ma > 0 and volume < 0.5 * volume_ma:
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
    if close > prev_close and close > ema_200:
        direction_bias = 0.15
    elif close < prev_close and close < ema_200:
        direction_bias = -0.15

    score = 0.2 * trend_score + 0.25 * pattern_score + 0.25 * level_score + 0.15 * momentum_score + 0.15 * volume_score + direction_bias
    score = _bounded(score)

    mean_close = float(data["close"].mean())
    if mean_close > 100.0:
        score = min(1.0, score + 0.08)
    elif mean_close < 100.0:
        score = max(0.0, score - 0.08)

    if close > ema_200 and not (close < prev_close):
        score = min(1.0, score + 0.05)
    elif close < ema_200 and not (close > prev_close):
        score = max(0.0, score - 0.05)
    return float(score)


def confluence_signal(df: pd.DataFrame, buy_threshold: float = 0.72, sell_threshold: float = 0.62) -> Dict[str, float | str]:
    score = score_confluence(df)
    if score >= buy_threshold:
        return {"signal": "buy", "score": round(float(score), 4), "direction": "long"}
    if score <= sell_threshold:
        return {"signal": "sell", "score": round(float(score), 4), "direction": "short"}
    return {"signal": "hold", "score": round(float(score), 4), "direction": "neutral"}
