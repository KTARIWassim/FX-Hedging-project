import numpy as np
import pandas as pd
from scipy.stats import norm


class HedgingEngine:

    def __init__(self, spot_rates, domestic_rate=0.08, foreign_rates=None):
        self.spot_rates = spot_rates
        self.domestic_rate = domestic_rate
        self.foreign_rates = foreign_rates or {"EUR_TND": 0.04, "USD_TND": 0.05, "GBP_TND": 0.05}

    def forward_rate(self, pair, maturity_years):
        spot = self.spot_rates[pair]
        r_d = self.domestic_rate
        r_f = self.foreign_rates.get(pair, 0.04)
        return spot * np.exp((r_d - r_f) * maturity_years)

    def forward_hedge_pnl(self, pair, notional, maturity_years, direction="payable"):
        fwd = self.forward_rate(pair, maturity_years)
        spot = self.spot_rates[pair]
        if direction == "payable":
            cost_unhedged = notional
            cost_hedged = notional * (fwd / spot)
            premium = cost_hedged - cost_unhedged
        else:
            cost_unhedged = notional
            cost_hedged = notional * (fwd / spot)
            premium = cost_unhedged - cost_hedged
        return {
            "pair": pair,
            "spot": spot,
            "forward": round(fwd, 4),
            "notional": notional,
            "hedge_cost_tnd": round(premium, 2),
            "hedge_cost_pct": round(premium / notional * 100, 4)
        }

    def option_premium(self, pair, strike_pct, maturity_years, volatility, option_type="put"):
        spot = self.spot_rates[pair]
        strike = spot * strike_pct
        r = self.domestic_rate
        r_f = self.foreign_rates.get(pair, 0.04)
        d1 = (np.log(spot / strike) + (r - r_f + 0.5 * volatility**2) * maturity_years) / (volatility * np.sqrt(maturity_years))
        d2 = d1 - volatility * np.sqrt(maturity_years)
        if option_type == "call":
            price = spot * np.exp(-r_f * maturity_years) * norm.cdf(d1) - strike * np.exp(-r * maturity_years) * norm.cdf(d2)
        else:
            price = strike * np.exp(-r * maturity_years) * norm.cdf(-d2) - spot * np.exp(-r_f * maturity_years) * norm.cdf(-d1)
        return {
            "pair": pair,
            "spot": spot,
            "strike": round(strike, 4),
            "premium_per_unit": round(price, 4),
            "premium_pct": round(price / spot * 100, 4),
            "delta": round(norm.cdf(d1) if option_type == "call" else norm.cdf(d1) - 1, 4)
        }

    def option_hedge_pnl(self, pair, notional, maturity_years, volatility, strike_pct=1.0):
        opt = self.option_premium(pair, strike_pct, maturity_years, volatility, "put")
        total_premium = opt["premium_per_unit"] / self.spot_rates[pair] * notional
        return {
            "pair": pair,
            "notional": notional,
            "premium_tnd": round(total_premium, 2),
            "premium_pct": opt["premium_pct"],
            "max_loss": round(total_premium, 2),
            "protection_level": opt["strike"]
        }

    def natural_hedge_savings(self, exposures_df):
        net = exposures_df.groupby("currency_pair").apply(
            lambda g: pd.Series({
                "payable": g.loc[g["direction"] == "payable", "notional_tnd"].sum(),
                "receivable": g.loc[g["direction"] == "receivable", "notional_tnd"].sum(),
            })
        )
        net["natural_offset"] = net[["payable", "receivable"]].min(axis=1)
        net["residual_exposure"] = abs(net["payable"] - net["receivable"])
        net["offset_ratio"] = (net["natural_offset"] / net[["payable", "receivable"]].max(axis=1)).round(4)
        return net

    def compare_strategies(self, pair, notional, maturity_years, volatility):
        fwd = self.forward_hedge_pnl(pair, notional, maturity_years)
        opt = self.option_hedge_pnl(pair, notional, maturity_years, volatility)
        return pd.DataFrame([
            {"strategy": "Unhedged", "cost_tnd": 0, "max_loss": "Unlimited", "upside": "Full"},
            {"strategy": "Forward", "cost_tnd": fwd["hedge_cost_tnd"], "max_loss": fwd["hedge_cost_tnd"], "upside": "None"},
            {"strategy": "Put Option", "cost_tnd": opt["premium_tnd"], "max_loss": opt["premium_tnd"], "upside": "Full"}
        ])


if __name__ == "__main__":
    spots = {"EUR_TND": 3.34, "USD_TND": 3.13, "GBP_TND": 3.81}
    engine = HedgingEngine(spots)
    print("Forward Rates (6M):")
    for pair in spots:
        fwd = engine.forward_rate(pair, 0.5)
        print(f"  {pair}: {fwd:.4f}")
    print("\nStrategy Comparison (EUR_TND, 2.5M TND, 6M):")
    print(engine.compare_strategies("EUR_TND", 2500000, 0.5, 0.08).to_string(index=False))
