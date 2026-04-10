import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from src.data_loader import DataLoader
from src.exposure_engine import ExposureEngine
from src.hedging_strategies import HedgingEngine
from src.monte_carlo import MonteCarloSimulator
from src.var_calculator import VaRCalculator
from src.scenario_analysis import ScenarioEngine


def test_data_loader():
    loader = DataLoader()
    rates = loader.load_fx_rates()
    assert not rates.empty
    assert "EUR_TND" in rates.columns
    returns = loader.compute_returns(rates)
    assert len(returns) == len(rates) - 1
    stats = loader.get_rate_statistics(rates)
    assert "mean" in stats.columns
    print("[PASS] DataLoader")


def test_exposure_engine():
    loader = DataLoader()
    exposures = loader.load_exposures()
    engine = ExposureEngine(exposures)
    net = engine.net_exposure_by_currency()
    assert len(net) > 0
    assert "net_exposure" in net.columns
    summary = engine.summary()
    assert summary["total_gross_exposure"] > 0
    assert summary["hhi"] > 0
    conc = engine.concentration_risk()
    assert abs(sum(conc["concentration_pct"].values()) - 100) < 0.1
    print("[PASS] ExposureEngine")


def test_hedging_engine():
    spots = {"EUR_TND": 3.34, "USD_TND": 3.13}
    engine = HedgingEngine(spots)
    fwd = engine.forward_rate("EUR_TND", 0.5)
    assert fwd > 0
    assert fwd != spots["EUR_TND"]
    opt = engine.option_premium("EUR_TND", 1.0, 0.5, 0.08)
    assert opt["premium_per_unit"] > 0
    comp = engine.compare_strategies("EUR_TND", 1000000, 0.5, 0.08)
    assert len(comp) == 3
    print("[PASS] HedgingEngine")


def test_monte_carlo():
    spots = {"EUR_TND": 3.34}
    vols = {"EUR_TND": 0.06}
    sim = MonteCarloSimulator(spots, vols)
    paths = sim.simulate_paths(n_simulations=1000, n_steps=52)
    assert paths["EUR_TND"].shape == (1000, 53)
    stats = sim.terminal_distribution(paths)
    assert abs(stats["EUR_TND"]["mean"] - 3.34) < 0.5
    pnl = sim.portfolio_pnl(paths, {"EUR_TND": -1000000})
    assert len(pnl) == 1000
    es = sim.expected_shortfall(pnl)
    assert es < 0
    print("[PASS] MonteCarloSimulator")


def test_var_calculator():
    np.random.seed(42)
    returns = pd.Series(np.random.normal(0.001, 0.02, 100))
    calc = VaRCalculator()
    param = calc.parametric_var(returns, 1000000)
    assert "VaR_95" in param
    assert param["VaR_95"]["var_tnd"] > 0
    hist = calc.historical_var(returns, 1000000)
    assert hist["VaR_95"]["var_tnd"] > 0
    comp = calc.compare_methods(returns, 1000000)
    assert len(comp) == 3
    print("[PASS] VaRCalculator")


def test_scenario_engine():
    spots = {"EUR_TND": 3.34, "USD_TND": 3.13}
    exposures = {"EUR_TND": -5000000, "USD_TND": -3000000}
    engine = ScenarioEngine(spots, exposures)
    result = engine.apply_scenario({"EUR_TND": 0.10, "USD_TND": 0.05})
    assert result["total_pnl"] < 0
    presets = engine.run_all_presets()
    assert len(presets) == len(ScenarioEngine.PRESETS)
    sens = engine.sensitivity_analysis("EUR_TND")
    assert len(sens) > 0
    be = engine.breakeven_rate("EUR_TND")
    assert be is not None
    print("[PASS] ScenarioEngine")


if __name__ == "__main__":
    test_data_loader()
    test_exposure_engine()
    test_hedging_engine()
    test_monte_carlo()
    test_var_calculator()
    test_scenario_engine()
    print("\n[ALL TESTS PASSED]")
