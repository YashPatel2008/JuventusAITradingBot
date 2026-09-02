from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from config import DEFAULT_CONFIG, load_config
from confluence_engine import score_row
from strategy import (
    apply_slippage,
    commission_cost,
    compute_qty,
    evaluate_entry,
    prepare_market_data,
    should_exit_long,
)


@dataclass
class BacktestResult:
    total_return: float
    sharpe_ratio: float
    profit_factor: float
    win_rate: float
    max_drawdown: float
    trades: int


class Backtester:
    def __init__(
        self,
        data: Union[List[Dict[str, Any]], pd.DataFrame],
        starting_equity: Optional[float] = None,
        account_client: Optional[Any] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.data = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        self.account_client = account_client
        if config is not None:
            self.config = dict(config)
        else:
            try:
                self.config = load_config(".env")
            except Exception:
                self.config = dict(DEFAULT_CONFIG)

        if starting_equity is not None:
            self.starting_equity = float(starting_equity)
        elif account_client is not None:
            try:
                self.starting_equity = float(account_client.get_equity())
            except Exception:
                self.starting_equity = 10000.0
        else:
            self.starting_equity = 10000.0

        if not math.isfinite(self.starting_equity) or self.starting_equity <= 0:
            self.starting_equity = 10000.0

    def _record(self, pnl: float, pnl_history: List[float]) -> None:
        pnl_history.append(pnl)

    def run(self) -> BacktestResult:
        if self.data.empty:
            return BacktestResult(0.0, 0.0, 0.0, 0.0, 0.0, 0)

        processed = prepare_market_data(self.data, self.config)
        if processed.empty:
            return BacktestResult(0.0, 0.0, 0.0, 0.0, 0.0, 0)

        equity = max(float(self.starting_equity), 1e-9)
        starting_equity = equity
        qty = 0
        entry_fill: Optional[float] = None
        stop_price: Optional[float] = None
        target_price: Optional[float] = None
        entry_commission = 0.0
        pnl_history: List[float] = []
        trades = 0

        for i in range(1, len(processed)):
            row = processed.iloc[i]
            prev = processed.iloc[i - 1]
            score = score_row(row, prev)
            bar_open = float(row["open"])
            bar_high = float(row["high"])
            bar_low = float(row["low"])
            bar_close = float(row["close"])

            if qty > 0 and entry_fill is not None and stop_price is not None and target_price is not None:
                exit_price = None
                if bar_low <= stop_price:
                    exit_price = min(bar_open, stop_price)
                elif bar_high >= target_price:
                    exit_price = max(bar_open, target_price)
                elif should_exit_long(score, row, self.config):
                    exit_price = bar_close

                if exit_price is not None:
                    sell_fill = apply_slippage(float(exit_price), "sell", self.config)
                    pnl = (sell_fill - entry_fill) * qty - entry_commission - commission_cost(qty, self.config)
                    self._record(pnl, pnl_history)
                    equity += pnl
                    qty = 0
                    entry_fill = None
                    stop_price = None
                    target_price = None
                    entry_commission = 0.0

            if qty == 0:
                decision = evaluate_entry(processed.iloc[i - 1 : i + 1], self.config)
                if decision.get("signal") != "buy":
                    continue
                raw_entry = bar_close
                stop = float(decision["stop"])
                target = float(decision["target"])
                shares = compute_qty(equity, raw_entry, stop, self.config)
                if shares <= 0:
                    continue
                entry_fill = apply_slippage(raw_entry, "buy", self.config)
                entry_commission = commission_cost(shares, self.config)
                qty = shares
                stop_price = stop
                target_price = target
                trades += 1

        if qty > 0 and entry_fill is not None:
            final_close = float(processed.iloc[-1]["close"])
            sell_fill = apply_slippage(final_close, "sell", self.config)
            pnl = (sell_fill - entry_fill) * qty - entry_commission - commission_cost(qty, self.config)
            self._record(pnl, pnl_history)
            equity += pnl

        closed = len(pnl_history)
        wins = sum(1 for pnl in pnl_history if pnl > 0)
        gross_profit = sum(pnl for pnl in pnl_history if pnl > 0)
        gross_loss = abs(sum(pnl for pnl in pnl_history if pnl < 0))
        total_return_pct = ((equity - starting_equity) / starting_equity) * 100.0
        win_rate = (wins / max(closed, 1)) if closed else 0.0
        profit_factor = gross_profit / max(gross_loss, 1e-6)
        trade_returns = pd.Series([pnl / starting_equity for pnl in pnl_history]) if pnl_history else pd.Series(dtype=float)
        mean_return = trade_returns.mean() if not trade_returns.empty else 0.0
        std_return = trade_returns.std(ddof=0) if not trade_returns.empty else 0.0
        sharpe_ratio = (mean_return / std_return) if std_return > 0 else 0.0
        if not math.isfinite(sharpe_ratio):
            sharpe_ratio = 0.0

        peak = starting_equity
        max_drawdown = 0.0
        running_balance = starting_equity
        for pnl in pnl_history:
            running_balance += pnl
            if running_balance > peak:
                peak = running_balance
            drawdown = ((peak - running_balance) / peak) if peak > 0 else 0.0
            max_drawdown = max(max_drawdown, drawdown)

        return BacktestResult(
            total_return=total_return_pct,
            sharpe_ratio=float(sharpe_ratio),
            profit_factor=float(profit_factor),
            win_rate=float(win_rate),
            max_drawdown=float(max_drawdown),
            trades=int(trades),
        )
