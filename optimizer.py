import json
from typing import Any, Dict, List

import optuna
import pandas as pd

from backtester import Backtester
from config import load_config


class StrategyOptimizer:
    def __init__(self, data: pd.DataFrame, config_path: str = ".env"):
        self.data = data
        self.config = load_config(config_path)

    def objective(self, trial: optuna.Trial) -> float:
        ema_short = trial.suggest_int("ema_short", 8, 24)
        ema_long = trial.suggest_int("ema_long", 100, 240)
        rsi_window = trial.suggest_int("rsi_window", 10, 20)
        buy_threshold = trial.suggest_float("buy_threshold", 0.65, 0.85)
        exit_threshold = trial.suggest_float("exit_threshold", 0.45, 0.7)
        stop_loss_mult = trial.suggest_float("stop_loss_mult", 1.0, 2.5)

        self.config["EMA_SHORT"] = ema_short
        self.config["EMA_LONG"] = ema_long
        self.config["RSI_WINDOW"] = rsi_window
        self.config["BUY_THRESHOLD"] = buy_threshold
        self.config["EXIT_THRESHOLD"] = exit_threshold
        self.config["STOP_LOSS_MULTIPLIER"] = stop_loss_mult
        self.config["AI_VETO_ENABLED"] = False

        result = Backtester(self.data, starting_equity=100000.0, config=self.config).run()
        score = (
            result.sharpe_ratio
            + min(result.total_return / 100.0, 1.0)
            + min(result.profit_factor / 5.0, 1.0)
            + (result.win_rate * 2.0)
        )
        return float(score)

    def optimize(self, n_trials: int = 8) -> Dict[str, Any]:
        study = optuna.create_study(direction="maximize")
        study.optimize(self.objective, n_trials=n_trials)
        best = study.best_trial.params
        self.config.update(best)
        with open("strategy_config.json", "w", encoding="utf-8") as fh:
            json.dump(self.config, fh, indent=2)
        return best
