import numpy as np
import pandas as pd


class ScenarioEngine:

    PRESETS = {
        "eur_crisis": {
            "name": "EUR Crisis",
            "description": "European debt crisis scenario — EUR depreciates sharply",
            "shocks": {"EUR_TND": -0.10, "USD_TND": 0.05, "GBP_TND": -0.03}
        },
        "usd_surge": {
            "name": "USD Surge",
            "description": "Dollar strengthening on Fed hawkishness",
            "shocks": {"EUR_TND": -0.02, "USD_TND": 0.12, "GBP_TND": 0.04}
        },
        "tnd_devaluation": {
            "name": "TND Devaluation",
            "description": "Central Bank of Tunisia devalues the dinar by 15%",
            "shocks": {"EUR_TND": 0.15, "USD_TND": 0.15, "GBP_TND": 0.15}
        },
        "global_risk_off": {
            "name": "Global Risk-Off",
            "description": "Flight to safety — USD strengthens, EM currencies weaken",
            "shocks": {"EUR_TND": 0.05, "USD_TND": 0.10, "GBP_TND": 0.06}
        },
        "benign": {
            "name": "Benign Environment",
            "description": "Stable macro — minimal FX moves",
            "shocks": {"EUR_TND": 0.01, "USD_TND": -0.01, "GBP_TND": 0.005}
        }
    }

    def __init__(self, spot_rates, exposures_dict):
        self.spot_rates = spot_rates
        self.exposures = exposures_dict

    def apply_scenario(self, shocks):
        results = {}
        total_pnl = 0
        for pair, notional in self.exposures.items():
            shock = shocks.get(pair, 0)
            spot = self.spot_rates[pair]
            new_rate = spot * (1 + shock)
            pnl = notional * shock
            results[pair] = {
                "spot": spot,
                "shocked_rate": round(new_rate, 4),
                "shock_pct": round(shock * 100, 2),
                "notional": notional,
                "pnl_tnd": round(pnl, 2)
            }
            total_pnl += pnl
        results["total_pnl"] = round(total_pnl, 2)
        return results

    def run_preset(self, preset_name):
        if preset_name not in self.PRESETS:
            raise ValueError(f"Unknown preset: {preset_name}. Available: {list(self.PRESETS.keys())}")
        preset = self.PRESETS[preset_name]
        result = self.apply_scenario(preset["shocks"])
        result["scenario_name"] = preset["name"]
        result["scenario_description"] = preset["description"]
        return result

    def run_all_presets(self):
        summary = []
        for name, preset in self.PRESETS.items():
            result = self.apply_scenario(preset["shocks"])
            summary.append({
                "scenario": preset["name"],
                "description": preset["description"],
                "total_pnl": result["total_pnl"]
            })
        return pd.DataFrame(summary).sort_values("total_pnl")

    def sensitivity_analysis(self, pair, shock_range=None):
        if shock_range is None:
            shock_range = np.arange(-0.20, 0.21, 0.01)
        results = []
        notional = self.exposures.get(pair, 0)
        for shock in shock_range:
            pnl = notional * shock
            results.append({
                "shock_pct": round(shock * 100, 1),
                "pnl_tnd": round(pnl, 2),
                "new_rate": round(self.spot_rates[pair] * (1 + shock), 4)
            })
        return pd.DataFrame(results)

    def breakeven_rate(self, pair, target_pnl=0):
        notional = self.exposures.get(pair, 0)
        if notional == 0:
            return None
        shock_needed = target_pnl / notional
        return {
            "pair": pair,
            "current_rate": self.spot_rates[pair],
            "breakeven_rate": round(self.spot_rates[pair] * (1 + shock_needed), 4),
            "required_move_pct": round(shock_needed * 100, 2)
        }


if __name__ == "__main__":
    spots = {"EUR_TND": 3.34, "USD_TND": 3.13, "GBP_TND": 3.81}
    exposures = {"EUR_TND": -7200000, "USD_TND": -6800000, "GBP_TND": -300000}

    engine = ScenarioEngine(spots, exposures)
    print("Scenario Analysis Summary:")
    print(engine.run_all_presets().to_string(index=False))
    print("\nTND Devaluation Detail:")
    result = engine.run_preset("tnd_devaluation")
    for pair in spots:
        r = result[pair]
        print(f"  {pair}: {r['spot']} -> {r['shocked_rate']} | PnL: {r['pnl_tnd']:,.0f} TND")
    print(f"  Total PnL: {result['total_pnl']:,.0f} TND")
