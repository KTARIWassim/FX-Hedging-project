import numpy as np
import pandas as pd


class MonteCarloSimulator:

    def __init__(self, spot_rates, volatilities, drift_rates=None, correlation_matrix=None, seed=42):
        self.spot_rates = spot_rates
        self.volatilities = volatilities
        self.pairs = list(spot_rates.keys())
        self.drift_rates = drift_rates or {p: 0.0 for p in self.pairs}
        self.n_assets = len(self.pairs)
        self.rng = np.random.default_rng(seed)

        if correlation_matrix is not None:
            self.corr_matrix = correlation_matrix
        else:
            self.corr_matrix = np.eye(self.n_assets)

        self.cholesky = np.linalg.cholesky(self.corr_matrix)

    def simulate_paths(self, n_simulations=10000, n_steps=52, dt=1/52):
        paths = {}
        for idx, pair in enumerate(self.pairs):
            s0 = self.spot_rates[pair]
            mu = self.drift_rates[pair]
            sigma = self.volatilities[pair]
            z_independent = self.rng.standard_normal((n_simulations, n_steps))
            z_correlated = z_independent @ self.cholesky.T if self.n_assets > 1 else z_independent
            z = z_correlated[:, :] if self.n_assets == 1 else z_correlated
            log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
            log_price_paths = np.cumsum(log_returns, axis=1)
            price_paths = s0 * np.exp(np.column_stack([np.zeros(n_simulations), log_price_paths]))
            paths[pair] = price_paths
        return paths

    def terminal_distribution(self, paths):
        stats = {}
        for pair, price_paths in paths.items():
            terminal = price_paths[:, -1]
            stats[pair] = {
                "mean": round(float(np.mean(terminal)), 4),
                "std": round(float(np.std(terminal)), 4),
                "median": round(float(np.median(terminal)), 4),
                "percentile_5": round(float(np.percentile(terminal, 5)), 4),
                "percentile_95": round(float(np.percentile(terminal, 95)), 4),
                "min": round(float(np.min(terminal)), 4),
                "max": round(float(np.max(terminal)), 4),
                "skewness": round(float(pd.Series(terminal).skew()), 4),
                "kurtosis": round(float(pd.Series(terminal).kurtosis()), 4)
            }
        return stats

    def portfolio_pnl(self, paths, exposures):
        total_pnl = np.zeros(paths[list(paths.keys())[0]].shape[0])
        for pair, notional in exposures.items():
            if pair in paths:
                spot = self.spot_rates[pair]
                terminal = paths[pair][:, -1]
                rate_change = (terminal - spot) / spot
                total_pnl += notional * rate_change
        return total_pnl

    def expected_shortfall(self, pnl_array, confidence=0.95):
        var_threshold = np.percentile(pnl_array, (1 - confidence) * 100)
        tail_losses = pnl_array[pnl_array <= var_threshold]
        return float(np.mean(tail_losses)) if len(tail_losses) > 0 else var_threshold


if __name__ == "__main__":
    spots = {"EUR_TND": 3.34, "USD_TND": 3.13, "GBP_TND": 3.81}
    vols = {"EUR_TND": 0.06, "USD_TND": 0.08, "GBP_TND": 0.09}

    sim = MonteCarloSimulator(spots, vols)
    paths = sim.simulate_paths(n_simulations=10000)

    print("Terminal Distribution Statistics:")
    stats = sim.terminal_distribution(paths)
    for pair, s in stats.items():
        print(f"\n{pair}:")
        for k, v in s.items():
            print(f"  {k}: {v}")

    exposures = {"EUR_TND": -5000000, "USD_TND": -3000000, "GBP_TND": -500000}
    pnl = sim.portfolio_pnl(paths, exposures)
    print(f"\nPortfolio PnL (Mean): {np.mean(pnl):,.0f} TND")
    print(f"Portfolio PnL (Std): {np.std(pnl):,.0f} TND")
    es = sim.expected_shortfall(pnl)
    print(f"Expected Shortfall (95%): {es:,.0f} TND")
