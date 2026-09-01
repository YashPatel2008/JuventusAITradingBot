from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from gemini_client import analyze_market_with_gemini


def _pattern_result(pattern: str, direction: str, confidence: float, price: float | None = None) -> Dict[str, Any]:
    return {
        "pattern": pattern,
        "direction": direction,
        "confidence": round(float(confidence), 4),
        "price": price,
    }


def detect_patterns(df: pd.DataFrame) -> List[Dict[str, Any]]:
    if df is None or df.empty or len(df) < 2:
        return []

    signals: List[Dict[str, Any]] = []
    rows = df.copy()
    rows["open"] = pd.to_numeric(rows.get("open", 0), errors="coerce")
    rows["high"] = pd.to_numeric(rows.get("high", 0), errors="coerce")
    rows["low"] = pd.to_numeric(rows.get("low", 0), errors="coerce")
    rows["close"] = pd.to_numeric(rows.get("close", 0), errors="coerce")
    rows["volume"] = pd.to_numeric(rows.get("volume", 0), errors="coerce")

    for idx in range(1, len(rows)):
        prev = rows.iloc[idx - 1]
        curr = rows.iloc[idx]
        prev2 = rows.iloc[idx - 2] if idx >= 2 else prev

        prev_body = abs(prev["close"] - prev["open"]) if pd.notna(prev["close"]) else 0.0
        curr_body = abs(curr["close"] - curr["open"]) if pd.notna(curr["close"]) else 0.0

        bullish_engulfing = (
            prev["close"] < prev["open"]
            and curr["close"] > curr["open"]
            and curr["close"] > prev["open"]
            and curr["open"] < prev["close"]
            and curr["close"] > prev["close"]
        )
        bearish_engulfing = (
            prev["close"] > prev["open"]
            and curr["close"] < curr["open"]
            and curr["close"] < prev["open"]
            and curr["open"] > prev["close"]
            and curr["close"] < prev["close"]
        )

        bullish_pin = (
            prev["close"] < prev["open"]
            and curr["close"] > curr["open"]
            and curr["low"] < min(curr["open"], curr["close"]) * 0.995
            and curr["close"] > prev["close"]
        )
        bearish_pin = (
            prev["close"] > prev["open"]
            and curr["close"] < curr["open"]
            and curr["high"] > max(curr["open"], curr["close"]) * 1.005
            and curr["close"] < prev["close"]
        )

        morning_star = (
            idx >= 2
            and prev2["close"] < prev2["open"]
            and prev["close"] < prev["open"]
            and curr["close"] > curr["open"]
            and curr["close"] > prev["close"]
            and curr["open"] < prev["close"]
        )
        evening_star = (
            idx >= 2
            and prev2["close"] > prev2["open"]
            and prev["close"] > prev["open"]
            and curr["close"] < curr["open"]
            and curr["close"] < prev["close"]
            and curr["open"] > prev["close"]
        )

        if bullish_engulfing:
            confidence = min(0.95, 0.65 + 0.25 * (curr_body / max(prev_body, 1e-6)))
            signals.append(_pattern_result("bullish_engulfing", "bullish", confidence, float(curr["close"])))
        elif bearish_engulfing:
            confidence = min(0.95, 0.65 + 0.25 * (curr_body / max(prev_body, 1e-6)))
            signals.append(_pattern_result("bearish_engulfing", "bearish", confidence, float(curr["close"])))
        elif bullish_pin:
            signals.append(_pattern_result("bullish_pin", "bullish", 0.72, float(curr["close"])))
        elif bearish_pin:
            signals.append(_pattern_result("bearish_pin", "bearish", 0.72, float(curr["close"])))
        elif morning_star:
            signals.append(_pattern_result("morning_star", "bullish", 0.8, float(curr["close"])))
        elif evening_star:
            signals.append(_pattern_result("evening_star", "bearish", 0.8, float(curr["close"])))

    if signals:
        try:
            llm_summary = analyze_market_with_gemini(signals)
            if llm_summary:
                signals[-1]["gemini_summary"] = llm_summary
        except Exception:
            pass

    return signals
