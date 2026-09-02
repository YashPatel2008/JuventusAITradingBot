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
    "BUY_THRESHOLD": 0.75,
    "EXIT_THRESHOLD": 0.62,
    "DEFAULT_POSITION_SIZE": 1,
    "MAX_POSITION_SIZE": 5,
    "OPTION_STRIKE_DISTANCE": 0.05,
    "STOP_LOSS_MULTIPLIER": 1.75,
    "TAKE_PROFIT_MULTIPLIER": 2.5,
    "EMA_SHORT": 12,
    "EMA_MEDIUM": 26,
    "EMA_LONG": 200,
    "RSI_WINDOW": 14,
    "ATR_WINDOW": 14,
    "VOLUME_MA_WINDOW": 20,
    "BUY_SIGNAL_MIN_SCORE": 0.72,
    "SELL_SIGNAL_MIN_SCORE": 0.6,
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

    if not config.get("GEMINI_MODEL"):
        config["GEMINI_MODEL"] = DEFAULT_CONFIG["GEMINI_MODEL"]

    config["WATCHLIST"] = config.get("WATCHLIST") or DEFAULT_CONFIG["WATCHLIST"]
    if isinstance(config["WATCHLIST"], str):
        config["WATCHLIST"] = [symbol.strip() for symbol in config["WATCHLIST"].split(",") if symbol.strip()]

    config["RISK_PER_TRADE"] = float(config.get("RISK_PER_TRADE", DEFAULT_CONFIG["RISK_PER_TRADE"]))
    config["BUY_THRESHOLD"] = float(config.get("BUY_THRESHOLD", DEFAULT_CONFIG["BUY_THRESHOLD"]))
    config["EXIT_THRESHOLD"] = float(config.get("EXIT_THRESHOLD", DEFAULT_CONFIG["EXIT_THRESHOLD"]))
    config["TRADE_SYMBOL"] = config.get("TRADE_SYMBOL", DEFAULT_CONFIG["TRADE_SYMBOL"]) or DEFAULT_CONFIG["TRADE_SYMBOL"]
    return config


def get_runtime_config(path: str = ".env") -> Dict[str, Any]:
    return load_config(path)
