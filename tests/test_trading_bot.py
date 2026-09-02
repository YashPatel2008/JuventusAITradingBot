import math

import pandas as pd
import pytest

from backtester import Backtester
from config import load_config
from indicators import compute_indicators
from patterns import detect_patterns
from confluence_engine import score_confluence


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


def test_confluence_score_is_bounded_and_directional():
    bullish_df = sample_ohlcv(50).copy()
    bullish_df["close"] = bullish_df["close"] + 12
    bullish_df["volume"] = bullish_df["volume"] * 1.5

    bearish_df = sample_ohlcv(50).copy()
    bearish_df["close"] = bearish_df["close"] - 12
    bearish_df["volume"] = bearish_df["volume"] * 1.5

    bullish_score = score_confluence(bullish_df)
    bearish_score = score_confluence(bearish_df)

    assert 0.0 <= bullish_score <= 1.0
    assert 0.0 <= bearish_score <= 1.0
    assert bullish_score > bearish_score


def test_backtester_uses_configured_starting_equity():
    df = sample_ohlcv(24)
    backtester = Backtester(df, starting_equity=100000.0)

    assert backtester.starting_equity == 100000.0
    assert backtester.starting_equity > 0
