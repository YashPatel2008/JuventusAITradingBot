from __future__ import annotations

import os
from typing import Any, Dict

from dotenv import dotenv_values


DEFAULT_CONFIG: Dict[str, Any] = {
    "ALPACA_API_KEY": "",
    "ALPACA_SECRET_KEY": "",
    "ALPACA_IS_PAPER": True,
    "ALPACA_PAPER": True,
    "GEMINI_API_KEY": "",
    "GEMINI_MODEL": "gemma-4-31b-it",
    "TICKERBOT_API_KEY": "",
    "TRADE_SYMBOL": "NVDA",
    "WATCHLIST": ["NVDA"],
    "RISK_PER_TRADE": 0.015,
    "BUY_THRESHOLD": 0.8,
    "EXIT_THRESHOLD": 0.5,
    "DEFAULT_POSITION_SIZE": 1,
    "MAX_POSITION_SIZE": 500,
    "MAX_NOTIONAL_FRACTION": 0.25,
    "OPTION_STRIKE_DISTANCE": 0.05,
    "STOP_LOSS_MULTIPLIER": 1.75,
    "TAKE_PROFIT_MULTIPLIER": 2.5,
    "SLIPPAGE_BPS": 5.0,
    "COMMISSION_PER_SHARE": 0.0,
    "CHOP_ATR_PCT": 0.008,
    "CHOP_EMA_SPREAD_PCT": 0.002,
    "AI_VETO_ENABLED": True,
    "AI_MIN_CONFIDENCE": 0.7,
    "EMA_SHORT": 12,
    "EMA_MEDIUM": 26,
    "EMA_LONG": 200,
    "RSI_WINDOW": 14,
    "ATR_WINDOW": 14,
    "VOLUME_MA_WINDOW": 20,
    "BUY_SIGNAL_MIN_SCORE": 0.72,
    "SELL_SIGNAL_MIN_SCORE": 0.6,
}

_FLOAT_KEYS = {
    "RISK_PER_TRADE",
    "BUY_THRESHOLD",
    "EXIT_THRESHOLD",
    "MAX_NOTIONAL_FRACTION",
    "STOP_LOSS_MULTIPLIER",
    "TAKE_PROFIT_MULTIPLIER",
    "SLIPPAGE_BPS",
    "COMMISSION_PER_SHARE",
    "CHOP_ATR_PCT",
    "CHOP_EMA_SPREAD_PCT",
    "AI_MIN_CONFIDENCE",
    "OPTION_STRIKE_DISTANCE",
    "BUY_SIGNAL_MIN_SCORE",
    "SELL_SIGNAL_MIN_SCORE",
}

_INT_KEYS = {
    "DEFAULT_POSITION_SIZE",
    "MAX_POSITION_SIZE",
    "EMA_SHORT",
    "EMA_MEDIUM",
    "EMA_LONG",
    "RSI_WINDOW",
    "ATR_WINDOW",
    "VOLUME_MA_WINDOW",
}


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off"}:
            return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def load_config(path: str = ".env") -> Dict[str, Any]:
    if not os.path.exists(path):
        raise ValueError(f"Configuration file not found: {path}")

    raw_values = dotenv_values(path)
    config = {**DEFAULT_CONFIG}

    for key, value in raw_values.items():
        if value is None:
            continue
        config[key] = value

    required_keys = ["ALPACA_API_KEY", "ALPACA_SECRET_KEY"]
    for key in required_keys:
        if not config.get(key):
            raise KeyError(f"Required environment variable missing: {key}")

    config["ALPACA_IS_PAPER"] = _coerce_bool(config.get("ALPACA_IS_PAPER", config.get("ALPACA_PAPER", True)))
    config["ALPACA_PAPER"] = config["ALPACA_IS_PAPER"]
    config["AI_VETO_ENABLED"] = _coerce_bool(config.get("AI_VETO_ENABLED", True))

    if not config.get("GEMINI_MODEL"):
        config["GEMINI_MODEL"] = DEFAULT_CONFIG["GEMINI_MODEL"]

    config["WATCHLIST"] = config.get("WATCHLIST") or DEFAULT_CONFIG["WATCHLIST"]
    if isinstance(config["WATCHLIST"], str):
        config["WATCHLIST"] = [symbol.strip() for symbol in config["WATCHLIST"].split(",") if symbol.strip()]

    config["TRADE_SYMBOL"] = config.get("TRADE_SYMBOL", DEFAULT_CONFIG["TRADE_SYMBOL"]) or DEFAULT_CONFIG["TRADE_SYMBOL"]

    for key in _FLOAT_KEYS:
        config[key] = float(config.get(key, DEFAULT_CONFIG[key]))
    for key in _INT_KEYS:
        config[key] = int(float(config.get(key, DEFAULT_CONFIG[key])))
    return config


def get_runtime_config(path: str = ".env") -> Dict[str, Any]:
    return load_config(path)
