from __future__ import annotations

import numpy as np
import pandas as pd


def safe_float(value: str | float | int | None, default: float = 0.0) -> float:
    try:
        return float(value) # type: ignore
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
    if df.empty:
        return df.copy()

    # Create explicit copy to prevent SettingWithCopyWarning
    result = df.copy()

    # Coerce price & volume columns to numeric float64
    for col in ["close", "open", "high", "low", "volume"]:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce").astype(float)
        else:
            result[col] = 0.0

    result["volume"] = result["volume"].fillna(0.0)

    # Exponential Moving Averages
    result["ema_12"] = result["close"].ewm(span=int(ema_short), adjust=False).mean()
    result["ema_26"] = result["close"].ewm(span=int(ema_medium), adjust=False).mean()
    result["ema_200"] = result["close"].ewm(span=int(ema_long), adjust=False).mean()

    # Parameter Bounds
    rsi_window = max(int(rsi_window), 2)
    atr_window = max(int(atr_window), 1)
    volume_ma_window = max(int(volume_ma_window), 1)

    # Relative Strength Index (Wilder's Smoothing)
    delta = result["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.ewm(com=rsi_window - 1, min_periods=rsi_window, adjust=False).mean()
    avg_loss = loss.ewm(com=rsi_window - 1, min_periods=rsi_window, adjust=False).mean()

    # Handle division by zero: if avg_loss == 0, RSI should be 100 (not 50)
    rs = np.where(avg_loss == 0, np.nan, avg_gain / avg_loss)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    
    # Where loss is 0 and gain > 0 -> RSI = 100; where both are 0 -> RSI = 50
    rsi = np.where(avg_loss == 0, np.where(avg_gain > 0, 100.0, 50.0), rsi)
    result["rsi_14"] = pd.Series(rsi, index=result.index).fillna(50.0)

    # MACD
    result["macd"] = result["ema_12"] - result["ema_26"]
    result["signal"] = result["macd"].ewm(span=9, adjust=False).mean()
    result["macd_histogram"] = result["macd"] - result["signal"]

    # Average True Range (ATR)
    high_low = result["high"] - result["low"]
    high_close = (result["high"] - result["close"].shift(1)).abs()
    low_close = (result["low"] - result["close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    result["atr"] = true_range.ewm(alpha=1.0 / atr_window, adjust=False).mean()

    # Volume Weighted Average Price (VWAP)
    typical_price = (result["high"] + result["low"] + result["close"]) / 3.0
    
    if isinstance(result.index, pd.DatetimeIndex):
        # Reset VWAP per daily trading session if datetime index exists
        session_groups = result.groupby(result.index.date)
        vwap_num = session_groups.apply(lambda g: (typical_price.loc[g.index] * g["volume"]).cumsum()).droplevel(0)
        vwap_den = session_groups["volume"].cumsum()
    else:
        vwap_num = (typical_price * result["volume"]).cumsum()
        vwap_den = result["volume"].cumsum()

    result["vwap"] = (vwap_num / vwap_den.replace(0, np.nan)).ffill().bfill()

    # Bollinger Bands
    rolling_mean = result["close"].rolling(window=20, min_periods=1).mean()
    rolling_std = result["close"].rolling(window=20, min_periods=1).std(ddof=0)
    result["bb_upper"] = rolling_mean + (rolling_std * 2.0)
    result["bb_lower"] = rolling_mean - (rolling_std * 2.0)
    result["bb_mid"] = rolling_mean

    # Volume Moving Average & Volume Spike
    volume_ma = result["volume"].rolling(window=volume_ma_window, min_periods=1).mean()
    result["volume_ma_20"] = volume_ma
    result["vol_spike"] = (result["volume"] > (1.5 * volume_ma)).astype(float)

    return result