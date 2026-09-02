import math

import pandas as pd
import pytest

from backtester import Backtester
from config import load_config
from indicators import compute_indicators
from patterns import detect_patterns
from confluence_engine import ai_allows_long, score_confluence


def sample_ohlcv(num_rows: int = 36):
    base = pd.DataFrame(
        {
            "open": [100.0 + i * 0.4 for i in range(num_rows)],
            "high": [101.0 + i * 0.45 for i in range(num_rows)],
            "low": [99.0 + i * 0.35 for i in range(num_rows)],
            "close": [100.5 + i * 0.42 for i in range(num_rows)],
            "volume": [1200 + i * 10 for i in range(num_rows)],
        }
    )
    base.index = pd.date_range("2024-01-01", periods=num_rows, freq="min")
    return base


def test_config_loads_required_values():
    config = load_config(".env")

    assert isinstance(config, dict)
    assert config["ALPACA_API_KEY"]
    assert config["ALPACA_SECRET_KEY"]
    assert isinstance(config["ALPACA_IS_PAPER"], bool)

    with pytest.raises((KeyError, ValueError)):
        load_config("missing.env")


def test_indicator_outputs_are_numeric_and_finite():
    df = sample_ohlcv()
    result = compute_indicators(df)

    required_fields = [
        "ema_12",
        "ema_26",
        "rsi_14",
        "macd",
        "signal",
        "atr",
        "vwap",
        "bb_upper",
        "bb_lower",
    ]

    for field in required_fields:
        assert field in result.columns
        series = result[field].dropna()
        assert not series.empty
        assert series.map(lambda x: math.isfinite(float(x))).all()


def test_pattern_detection_marks_bullish_engulfing():
    df = pd.DataFrame(
        {
            "open": [100.0, 102.0, 101.0, 104.0],
            "high": [101.5, 103.5, 102.0, 106.0],
            "low": [99.2, 100.5, 100.0, 102.5],
            "close": [99.8, 101.8, 103.2, 105.8],
            "volume": [1200, 1300, 1500, 1700],
        }
    )

    signals = detect_patterns(df)
    assert isinstance(signals, list)
    assert any(item["direction"] == "bullish" and item["pattern"] == "bullish_engulfing" for item in signals)


def test_pattern_detection_is_neutral_when_history_is_insufficient():
    df = sample_ohlcv(4)
    signals = detect_patterns(df)
    assert signals == [] or all(item["direction"] == "neutral" for item in signals)


def test_confluence_score_is_bounded_and_directional(monkeypatch):
    def fake_ai(summary):
        payload = summary[0] if isinstance(summary, list) and summary else {}
        if payload.get("trend_bull"):
            return "**Directional Bias**: Bullish\n**Confidence Score**: 85%\n**Executive Summary**: Strong bullish trend with strong volume and momentum support."
        return "**Directional Bias**: Bearish\n**Confidence Score**: 85%\n**Executive Summary**: Strong bearish trend with heavy selling pressure."

    monkeypatch.setattr("confluence_engine.analyze_market_with_gemini", fake_ai)

    bullish_df = sample_ohlcv(50).copy()
    bullish_close = [100 + i * 0.8 for i in range(50)]
    bullish_df["close"] = pd.Series(bullish_close, index=bullish_df.index)
    bullish_df["open"] = bullish_df["close"] - 0.7
    bullish_df["high"] = bullish_df["close"] + 1.5
    bullish_df["low"] = bullish_df["close"] - 1.5
    bullish_df["volume"] = pd.Series([1500 + i * 12 for i in range(50)], index=bullish_df.index)

    bearish_df = sample_ohlcv(50).copy()
    bearish_close = [200 - i * 0.8 for i in range(50)]
    bearish_df["close"] = pd.Series(bearish_close, index=bearish_df.index)
    bearish_df["open"] = bearish_df["close"] + 0.7
    bearish_df["high"] = bearish_df["close"] + 1.5
    bearish_df["low"] = bearish_df["close"] - 1.5
    bearish_df["volume"] = pd.Series([1500 + i * 12 for i in range(50)], index=bearish_df.index)

    bullish_score = score_confluence(bullish_df)
    bearish_score = score_confluence(bearish_df)

    assert 0.0 <= bullish_score <= 1.0
    assert 0.0 <= bearish_score <= 1.0
    assert bullish_score > 0.7
    assert bearish_score < 0.3
    assert bullish_score - bearish_score > 0.35


def test_confluence_uses_ai_bias_when_available(monkeypatch):
    def fake_ai(snapshot, api_key=None, model=None):
        return "**Directional Bias**: Bullish\n**Confidence Score**: 85%\n**Executive Summary**: Strong bullish trend with strong volume and momentum support."

    monkeypatch.setattr("confluence_engine.analyze_market_with_gemini", fake_ai)
    allowed, detail = ai_allows_long([{"close": 100.0}], {"AI_MIN_CONFIDENCE": 0.7})
    assert allowed is True
    assert "bullish" in detail


def test_backtester_uses_configured_starting_equity():
    df = sample_ohlcv(24)
    backtester = Backtester(df, starting_equity=100000.0, config={"AI_VETO_ENABLED": False})

    assert backtester.starting_equity == 100000.0
    assert backtester.starting_equity > 0


def test_backtester_risk_sizes_and_exits_with_stops():
    df = sample_ohlcv(80)
    config = {
        "AI_VETO_ENABLED": False,
        "BUY_THRESHOLD": 0.8,
        "EXIT_THRESHOLD": 0.5,
        "RISK_PER_TRADE": 0.015,
        "MAX_POSITION_SIZE": 500,
        "MAX_NOTIONAL_FRACTION": 0.25,
        "STOP_LOSS_MULTIPLIER": 1.75,
        "TAKE_PROFIT_MULTIPLIER": 2.5,
        "SLIPPAGE_BPS": 5.0,
        "COMMISSION_PER_SHARE": 0.0,
        "CHOP_ATR_PCT": 0.0001,
        "CHOP_EMA_SPREAD_PCT": 0.0001,
        "EMA_SHORT": 12,
        "EMA_MEDIUM": 26,
        "EMA_LONG": 200,
        "RSI_WINDOW": 14,
        "ATR_WINDOW": 14,
        "VOLUME_MA_WINDOW": 20,
    }
    result = Backtester(df, starting_equity=100000.0, config=config).run()
    assert result.trades >= 1
    assert result.total_return != 0.0
