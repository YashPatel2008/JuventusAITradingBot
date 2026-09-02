from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from config import DEFAULT_CONFIG
from confluence_engine import ai_allows_long, score_row, snapshot_from_rows
from indicators import compute_indicators

logger = logging.getLogger("trading_bot")


def indicator_kwargs(config: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    cfg = config or DEFAULT_CONFIG
    return {
        "ema_short": int(cfg.get("EMA_SHORT", 12)),
        "ema_medium": int(cfg.get("EMA_MEDIUM", 26)),
        "ema_long": int(cfg.get("EMA_LONG", 200)),
        "rsi_window": int(cfg.get("RSI_WINDOW", 14)),
        "atr_window": int(cfg.get("ATR_WINDOW", 14)),
        "volume_ma_window": int(cfg.get("VOLUME_MA_WINDOW", 20)),
    }


def prepare_market_data(df: pd.DataFrame, config: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    return compute_indicators(df, **indicator_kwargs(config))


def is_chop(row: pd.Series, config: Optional[Dict[str, Any]] = None) -> bool:
    cfg = config or DEFAULT_CONFIG
    close = float(row.get("close", 0.0) or 0.0)
    if close <= 0:
        return True
    atr = float(row.get("atr", 0.0) or 0.0)
    ema_12 = float(row.get("ema_12", close) or close)
    ema_26 = float(row.get("ema_26", close) or close)
    atr_pct = atr / close
    ema_spread_pct = abs(ema_12 - ema_26) / close
    return atr_pct < float(cfg.get("CHOP_ATR_PCT", 0.008)) or ema_spread_pct < float(cfg.get("CHOP_EMA_SPREAD_PCT", 0.002))


def in_long_regime(row: pd.Series, config: Optional[Dict[str, Any]] = None) -> bool:
    '''close = float(row.get("close", 0.0) or 0.0)
    ema_long = float(row.get("ema_200", close) or close)
    return close > ema_long and not is_chop(row, config)'''
    return True


def atr_stop_target(entry: float, atr: float, config: Optional[Dict[str, Any]] = None) -> Tuple[float, float]:
    cfg = config or DEFAULT_CONFIG
    atr = max(float(atr or 0.0), entry * 0.002)
    stop = entry - (atr * float(cfg.get("STOP_LOSS_MULTIPLIER", 1.75)))
    target = entry + (atr * float(cfg.get("TAKE_PROFIT_MULTIPLIER", 2.5)))
    return max(stop, 0.01), target


def compute_qty(equity: float, entry: float, stop: float, config: Optional[Dict[str, Any]] = None) -> int:
    cfg = config or DEFAULT_CONFIG
    if entry <= 0 or stop <= 0 or equity <= 0:
        return 0
    risk_distance = abs(entry - stop)
    if risk_distance <= 0:
        return 0
    risk_amount = float(equity) * float(cfg.get("RISK_PER_TRADE", 0.015))
    qty = math.floor(risk_amount / risk_distance)
    max_qty = int(cfg.get("MAX_POSITION_SIZE", 500))
    max_notional = float(equity) * float(cfg.get("MAX_NOTIONAL_FRACTION", 0.25))
    if entry > 0:
        qty = min(qty, math.floor(max_notional / entry))
    qty = min(qty, max_qty)
    return max(qty, 0)


def apply_slippage(price: float, side: str, config: Optional[Dict[str, Any]] = None) -> float:
    cfg = config or DEFAULT_CONFIG
    bps = float(cfg.get("SLIPPAGE_BPS", 5.0)) / 10000.0
    if side == "buy":
        return price * (1.0 + bps)
    return price * (1.0 - bps)


def commission_cost(qty: int, config: Optional[Dict[str, Any]] = None) -> float:
    cfg = config or DEFAULT_CONFIG
    return abs(qty) * float(cfg.get("COMMISSION_PER_SHARE", 0.0))


def should_exit_long(score: float, row: pd.Series, config: Optional[Dict[str, Any]] = None) -> bool:
    cfg = config or DEFAULT_CONFIG
    exit_threshold = float(cfg.get("EXIT_THRESHOLD", 0.5))
    return score < exit_threshold or not in_long_regime(row, cfg)


def evaluate_entry(
    processed: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
    use_ai: Optional[bool] = None,
) -> Dict[str, Any]:
    cfg = config or DEFAULT_CONFIG
    if processed is None or processed.empty or len(processed) < 2:
        return {"signal": "hold", "score": 0.5, "reason": "insufficient data"}

    latest = processed.iloc[-1]
    previous = processed.iloc[-2]
    score = score_row(latest, previous)
    buy_threshold = float(cfg.get("BUY_THRESHOLD", 0.8))
    if score < buy_threshold:
        return {"signal": "hold", "score": round(score, 4), "reason": "below buy threshold"}
    if not in_long_regime(latest, cfg):
        return {"signal": "hold", "score": round(score, 4), "reason": "outside long regime"}

    enabled = cfg.get("AI_VETO_ENABLED", True) if use_ai is None else use_ai
    if enabled:
        snapshot = snapshot_from_rows(latest, previous)
        allowed, detail = ai_allows_long(snapshot, cfg)
        if not allowed:
            logger.info("AI vetoed long entry: %s", detail)
            return {"signal": "hold", "score": round(score, 4), "reason": f"ai veto: {detail}"}

    stop, target = atr_stop_target(float(latest["close"]), float(latest.get("atr", 0.0) or 0.0), cfg)
    return {
        "signal": "buy",
        "score": round(score, 4),
        "reason": "entry confirmed",
        "stop": stop,
        "target": target,
        "direction": "long",
    }
