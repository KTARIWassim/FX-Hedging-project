import pandas as pd
import numpy as np
from pathlib import Path


class DataLoader:

    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)

    def load_fx_rates(self, filename="fx_rates.csv"):
        df = pd.read_csv(self.data_dir / filename, parse_dates=["date"])
        df.set_index("date", inplace=True)
        df.sort_index(inplace=True)
        return df

    def load_exposures(self, filename="exposures.csv"):
        return pd.read_csv(self.data_dir / filename)

    def compute_returns(self, rates_df, method="log"):
        if method == "log":
            return np.log(rates_df / rates_df.shift(1)).dropna()
        return rates_df.pct_change().dropna()

    def compute_volatility(self, returns_df, window=12):
        return returns_df.rolling(window=window).std() * np.sqrt(52)

    def get_correlation_matrix(self, returns_df):
        return returns_df.corr()

    def get_latest_rates(self, rates_df):
        return rates_df.iloc[-1].to_dict()

    def get_rate_statistics(self, rates_df):
        stats = pd.DataFrame({
            "mean": rates_df.mean(),
            "std": rates_df.std(),
            "min": rates_df.min(),
            "max": rates_df.max(),
            "last": rates_df.iloc[-1],
            "range_pct": ((rates_df.max() - rates_df.min()) / rates_df.mean()) * 100
        })
        return stats


if __name__ == "__main__":
    loader = DataLoader()
    rates = loader.load_fx_rates()
    returns = loader.compute_returns(rates)
    print("FX Rate Statistics:")
    print(loader.get_rate_statistics(rates))
    print("\nCorrelation Matrix:")
    print(loader.get_correlation_matrix(returns))
