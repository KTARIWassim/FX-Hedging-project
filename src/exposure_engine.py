import pandas as pd
import numpy as np


class ExposureEngine:

    def __init__(self, exposures_df):
        self.exposures = exposures_df.copy()
        self._prepare()

    def _prepare(self):
        self.exposures["signed_notional"] = self.exposures.apply(
            lambda r: r["notional_tnd"] if r["direction"] == "receivable" else -r["notional_tnd"],
            axis=1
        )

    def net_exposure_by_currency(self):
        grouped = self.exposures.groupby("currency_pair").agg(
            gross_payable=("notional_tnd", lambda x: x[self.exposures.loc[x.index, "direction"] == "payable"].sum()),
            gross_receivable=("notional_tnd", lambda x: x[self.exposures.loc[x.index, "direction"] == "receivable"].sum()),
            net_exposure=("signed_notional", "sum"),
            num_positions=("notional_tnd", "count")
        ).reset_index()
        grouped["natural_offset_ratio"] = (
            grouped[["gross_payable", "gross_receivable"]].min(axis=1) /
            grouped[["gross_payable", "gross_receivable"]].max(axis=1)
        ).round(4)
        return grouped

    def exposure_by_unit(self):
        return self.exposures.groupby(["business_unit", "currency_pair"]).agg(
            net_exposure=("signed_notional", "sum"),
            num_positions=("notional_tnd", "count")
        ).reset_index()

    def exposure_by_maturity(self):
        bins = [0, 3, 6, 12, float("inf")]
        labels = ["0-3M", "3-6M", "6-12M", "12M+"]
        self.exposures["maturity_bucket"] = pd.cut(
            self.exposures["maturity_months"], bins=bins, labels=labels, right=True
        )
        return self.exposures.groupby(["currency_pair", "maturity_bucket"]).agg(
            net_exposure=("signed_notional", "sum"),
            num_positions=("notional_tnd", "count")
        ).reset_index()

    def concentration_risk(self):
        total = self.exposures["notional_tnd"].sum()
        by_currency = self.exposures.groupby("currency_pair")["notional_tnd"].sum()
        concentration = (by_currency / total * 100).round(2)
        hhi = ((by_currency / total * 100) ** 2).sum()
        return {"concentration_pct": concentration.to_dict(), "hhi": round(hhi, 2)}

    def top_counterparties(self, n=5):
        return (
            self.exposures.groupby("counterparty")["notional_tnd"]
            .sum()
            .sort_values(ascending=False)
            .head(n)
        )

    def summary(self):
        net = self.net_exposure_by_currency()
        conc = self.concentration_risk()
        total_gross = self.exposures["notional_tnd"].sum()
        total_net = abs(self.exposures["signed_notional"].sum())
        return {
            "total_gross_exposure": total_gross,
            "total_net_exposure": total_net,
            "num_currencies": len(net),
            "num_positions": len(self.exposures),
            "hhi": conc["hhi"],
            "net_by_currency": net
        }


if __name__ == "__main__":
    from data_loader import DataLoader
    loader = DataLoader()
    exposures = loader.load_exposures()
    engine = ExposureEngine(exposures)
    summary = engine.summary()
    print(f"Total Gross Exposure: {summary['total_gross_exposure']:,.0f} TND")
    print(f"Total Net Exposure: {summary['total_net_exposure']:,.0f} TND")
    print(f"HHI Concentration: {summary['hhi']}")
    print("\nNet Exposure by Currency:")
    print(summary["net_by_currency"].to_string(index=False))
