from __future__ import annotations

import numpy as np
import pandas as pd


def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def compute_indicators(
    df: pd.DataFrame,
    ema_short: int = 12,
    ema_medium: int = 26,
    ema_long: int = 200,
    rsi_window: int = 14,
    atr_window: int = 14,
    volume_ma_window: int = 20,
) -> pd.DataFrame:
    result = df.copy()
    if result.empty:
        return result

    result["close"] = pd.to_numeric(result.get("close", 0), errors="coerce")
    result["open"] = pd.to_numeric(result.get("open", 0), errors="coerce")
    result["high"] = pd.to_numeric(result.get("high", 0), errors="coerce")
    result["low"] = pd.to_numeric(result.get("low", 0), errors="coerce")
    result["volume"] = pd.to_numeric(result.get("volume", 0), errors="coerce").fillna(0)

    result["ema_12"] = result["close"].ewm(span=int(ema_short), adjust=False).mean()
    result["ema_26"] = result["close"].ewm(span=int(ema_medium), adjust=False).mean()
    result["ema_200"] = result["close"].ewm(span=int(ema_long), adjust=False).mean()

    rsi_window = max(int(rsi_window), 2)
    atr_window = max(int(atr_window), 1)
    volume_ma_window = max(int(volume_ma_window), 1)

    delta = result["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=rsi_window - 1, min_periods=rsi_window, adjust=False).mean()
    avg_loss = loss.ewm(com=rsi_window - 1, min_periods=rsi_window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    result["rsi_14"] = 100 - (100 / (1 + rs))
    result["rsi_14"] = result["rsi_14"].fillna(50)

    result["macd"] = result["ema_12"] - result["ema_26"]
    result["signal"] = result["macd"].ewm(span=9, adjust=False).mean()
    result["macd_histogram"] = result["macd"] - result["signal"]

    high_low = result["high"] - result["low"]
    high_close = np.abs(result["high"] - result["close"].shift(1))
    low_close = np.abs(result["low"] - result["close"].shift(1))
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    result["atr"] = true_range.ewm(alpha=1 / atr_window, adjust=False).mean()

    typical_price = (result["high"] + result["low"] + result["close"]) / 3.0
    vwap_num = (typical_price * result["volume"]).cumsum()
    vwap_den = result["volume"].cumsum()
    result["vwap"] = vwap_num / vwap_den.replace(0, np.nan)

    rolling_mean = result["close"].rolling(window=20, min_periods=1).mean()
    rolling_std = result["close"].rolling(window=20, min_periods=1).std(ddof=0)
    result["bb_upper"] = rolling_mean + (rolling_std * 2)
    result["bb_lower"] = rolling_mean - (rolling_std * 2)
    result["bb_mid"] = rolling_mean

    volume_ma = result["volume"].rolling(window=volume_ma_window, min_periods=1).mean()
    result["volume_ma_20"] = volume_ma
    result["vol_spike"] = (result["volume"] > (1.5 * volume_ma)).astype(float)

    return result
