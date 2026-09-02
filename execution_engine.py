from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from alpaca_client import AlpacaClient
from config import load_config
from confluence_engine import score_row
from strategy import compute_qty, evaluate_entry, prepare_market_data, should_exit_long

logger = logging.getLogger("trading_bot")


class ExecutionEngine:
    def __init__(self, config_path: str = ".env"):
        self.config = load_config(config_path)
        self.client = AlpacaClient(config_path)

    def compute_position_size(self, symbol: str, entry_price: float, stop_price: float) -> int:
        equity = float(self.client.get_equity())
        return compute_qty(equity, entry_price, stop_price, self.config)

    def close_if_exit_signal(self, symbol: str, df: Any) -> Optional[Dict[str, Any]]:
        if not self.client.has_open_position(symbol):
            return None
        processed = prepare_market_data(df, self.config)
        if processed.empty or len(processed) < 2:
            return None
        latest = processed.iloc[-1]
        previous = processed.iloc[-2]
        score = score_row(latest, previous)
        if should_exit_long(score, latest, self.config):
            logger.info("Exit signal for %s score=%s", symbol, score)
            return self.client.close_position(symbol)
        return None

    def evaluate_signal(self, symbol: str, df: Any) -> Dict[str, Any]:
        processed = prepare_market_data(df, self.config)
        if self.client.has_open_position(symbol):
            closed = self.close_if_exit_signal(symbol, processed)
            if closed is not None:
                return {"signal": "sell", "order": closed}
            latest = processed.iloc[-1]
            previous = processed.iloc[-2] if len(processed) > 1 else latest
            return {"signal": "hold", "score": score_row(latest, previous), "reason": "position open"}

        decision = evaluate_entry(processed, self.config)
        if decision.get("signal") != "buy":
            return decision

        entry = float(processed.iloc[-1]["close"])
        stop = float(decision["stop"])
        target = float(decision["target"])
        qty = self.compute_position_size(symbol, entry, stop)
        if qty <= 0:
            return {"signal": "hold", "reason": "position size zero", "score": decision.get("score")}
        order = self.client.place_bracket_order(symbol, "buy", qty, entry, stop, target)
        return {"signal": "buy", "qty": qty, "stop": stop, "target": target, "order": order, "score": decision.get("score")}
