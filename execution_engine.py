import logging
import math
from typing import Any, Dict, Optional

from alpaca.trading.enums import OrderSide

from alpaca_client import AlpacaClient
from config import load_config
from confluence_engine import confluence_signal
from indicators import compute_indicators

logger = logging.getLogger("trading_bot")


class ExecutionEngine:
    def __init__(self, config_path: str = ".env"):
        self.config = load_config(config_path)
        self.client = AlpacaClient(config_path)

    def compute_position_size(self, symbol: str, entry_price: float, stop_price: float) -> int:
        if entry_price <= 0 or stop_price <= 0:
            return 0
        equity = float(self.client.get_equity())
        risk_amount = equity * float(self.config.get("RISK_PER_TRADE", 0.01))
        risk_distance = abs(entry_price - stop_price)
        if risk_distance <= 0:
            return 0
        qty = math.floor(risk_amount / risk_distance)
        max_qty = int(self.config.get("MAX_POSITION_SIZE", 5))
        return max(1, min(qty, max_qty)) if qty > 0 else 0

    def close_if_exit_signal(self, symbol: str, df: Any) -> Optional[Dict[str, Any]]:
        signal = confluence_signal(df, self.config.get("BUY_THRESHOLD", 0.75), self.config.get("EXIT_THRESHOLD", 0.62))
        if signal["signal"] == "sell":
            logger.info("Exit signal for %s: %s", symbol, signal)
            return self.client.close_position(symbol)
        return None

    def evaluate_signal(self, symbol: str, df: Any) -> Dict[str, Any]:
        signal = confluence_signal(df, self.config.get("BUY_THRESHOLD", 0.75), self.config.get("EXIT_THRESHOLD", 0.62))
        if signal["signal"] == "buy" and not self.client.has_open_position(symbol):
            latest = df.iloc[-1]
            entry = float(latest["close"])
            stop = float(latest.get("close", entry)) * 0.98
            qty = self.compute_position_size(symbol, entry, stop)
            if qty <= 0:
                return {"signal": "hold", "reason": "position size zero"}
            order = self.client.place_bracket_order(symbol, "buy", qty, entry, stop, entry * 1.04)
            return {"signal": "buy", "qty": qty, "order": order}
        return {"signal": signal["signal"], "score": signal["score"]}
