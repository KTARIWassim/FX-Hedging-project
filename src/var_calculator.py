import numpy as np
import pandas as pd
from scipy.stats import norm


class VaRCalculator:

    def __init__(self, confidence_levels=None):
        self.confidence_levels = confidence_levels or [0.90, 0.95, 0.99]

    def parametric_var(self, returns, notional, holding_period=1):
        mu = returns.mean()
        sigma = returns.std()
        results = {}
        for cl in self.confidence_levels:
            z = norm.ppf(1 - cl)
            var_pct = -(mu * holding_period + z * sigma * np.sqrt(holding_period))
            var_abs = var_pct * notional
            results[f"VaR_{int(cl*100)}"] = {
                "confidence": cl,
                "var_pct": round(float(var_pct) * 100, 4),
                "var_tnd": round(float(var_abs), 2),
                "holding_period": holding_period
            }
        return results

    def historical_var(self, returns, notional, holding_period=1):
        scaled_returns = returns * np.sqrt(holding_period)
        results = {}
        for cl in self.confidence_levels:
            var_pct = -np.percentile(scaled_returns, (1 - cl) * 100)
            var_abs = var_pct * notional
            results[f"VaR_{int(cl*100)}"] = {
                "confidence": cl,
                "var_pct": round(float(var_pct) * 100, 4),
                "var_tnd": round(float(var_abs), 2),
                "holding_period": holding_period
            }
        return results

    def monte_carlo_var(self, simulated_pnl):
        results = {}
        for cl in self.confidence_levels:
            var_value = -np.percentile(simulated_pnl, (1 - cl) * 100)
            results[f"VaR_{int(cl*100)}"] = {
                "confidence": cl,
                "var_tnd": round(float(var_value), 2)
            }
        return results

    def compare_methods(self, returns, notional, simulated_pnl=None, holding_period=1):
        param = self.parametric_var(returns, notional, holding_period)
        hist = self.historical_var(returns, notional, holding_period)
        rows = []
        for cl in self.confidence_levels:
            key = f"VaR_{int(cl*100)}"
            row = {
                "confidence": f"{int(cl*100)}%",
                "parametric_tnd": param[key]["var_tnd"],
                "historical_tnd": hist[key]["var_tnd"],
            }
            if simulated_pnl is not None:
                mc = self.monte_carlo_var(simulated_pnl)
                row["monte_carlo_tnd"] = mc[key]["var_tnd"]
            rows.append(row)
        return pd.DataFrame(rows)

    def rolling_var(self, returns, notional, window=12, confidence=0.95):
        z = norm.ppf(1 - confidence)
        rolling_std = returns.rolling(window=window).std()
        rolling_mean = returns.rolling(window=window).mean()
        rolling_var = -(rolling_mean + z * rolling_std) * notional
        return rolling_var.dropna()

    def backtest_var(self, returns, notional, confidence=0.95, window=12):
        var_series = self.rolling_var(returns, notional, window, confidence)
        actual_pnl = returns * notional
        aligned = pd.DataFrame({"var": var_series, "pnl": actual_pnl}).dropna()
        breaches = (aligned["pnl"] < -aligned["var"]).sum()
        expected_breaches = len(aligned) * (1 - confidence)
        return {
            "total_observations": len(aligned),
            "breaches": int(breaches),
            "expected_breaches": round(expected_breaches, 1),
            "breach_rate": round(breaches / len(aligned) * 100, 2),
            "expected_rate": round((1 - confidence) * 100, 2)
        }


if __name__ == "__main__":
    np.random.seed(42)
    returns = pd.Series(np.random.normal(0.001, 0.02, 52))
    notional = 5000000
    calc = VaRCalculator()
    print("Parametric VaR:")
    for k, v in calc.parametric_var(returns, notional).items():
        print(f"  {k}: {v['var_tnd']:,.0f} TND ({v['var_pct']:.2f}%)")
    print("\nHistorical VaR:")
    for k, v in calc.historical_var(returns, notional).items():
        print(f"  {k}: {v['var_tnd']:,.0f} TND ({v['var_pct']:.2f}%)")
    print("\nMethod Comparison:")
    print(calc.compare_methods(returns, notional).to_string(index=False))
