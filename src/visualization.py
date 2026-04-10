import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path


class FXVisualizer:

    COLORS = {
        "primary": "#1a1a2e",
        "accent": "#e94560",
        "secondary": "#0f3460",
        "success": "#16c79a",
        "warning": "#f5a623",
        "bg": "#0f0f1a",
        "text": "#e0e0e0",
        "grid": "#2a2a3e"
    }

    def __init__(self, output_dir="outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self._setup_style()

    def _setup_style(self):
        plt.rcParams.update({
            "figure.facecolor": self.COLORS["bg"],
            "axes.facecolor": self.COLORS["bg"],
            "axes.edgecolor": self.COLORS["grid"],
            "axes.labelcolor": self.COLORS["text"],
            "text.color": self.COLORS["text"],
            "xtick.color": self.COLORS["text"],
            "ytick.color": self.COLORS["text"],
            "grid.color": self.COLORS["grid"],
            "grid.alpha": 0.3,
            "font.family": "monospace",
            "font.size": 10
        })

    def plot_exposure_heatmap(self, exposure_by_unit_df, save=True):
        pivot = exposure_by_unit_df.pivot_table(
            index="business_unit", columns="currency_pair",
            values="net_exposure", aggfunc="sum", fill_value=0
        )
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(
            pivot / 1e6, annot=True, fmt=".2f", cmap="RdYlGn_r",
            linewidths=0.5, linecolor=self.COLORS["grid"],
            cbar_kws={"label": "Net Exposure (M TND)"},
            ax=ax
        )
        ax.set_title("FX Exposure Heatmap by Business Unit", fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("")
        ax.set_ylabel("")
        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "exposure_heatmap.png", dpi=150, bbox_inches="tight")
        return fig

    def plot_hedge_comparison(self, comparison_df, save=True):
        fig, ax = plt.subplots(figsize=(8, 5))
        strategies = comparison_df["strategy"]
        costs = comparison_df["cost_tnd"].astype(float)
        colors = [self.COLORS["accent"], self.COLORS["secondary"], self.COLORS["success"]]
        bars = ax.bar(strategies, costs, color=colors[:len(strategies)], edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, costs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + abs(costs.max()) * 0.02,
                    f"{val:,.0f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.set_title("Hedging Strategy Cost Comparison", fontsize=14, fontweight="bold", pad=15)
        ax.set_ylabel("Cost (TND)")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.grid(axis="y", alpha=0.2)
        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "hedge_comparison.png", dpi=150, bbox_inches="tight")
        return fig

    def plot_monte_carlo_paths(self, paths_dict, pair, n_display=200, save=True):
        paths = paths_dict[pair]
        fig, ax = plt.subplots(figsize=(12, 6))
        for i in range(min(n_display, paths.shape[0])):
            ax.plot(paths[i], alpha=0.05, color=self.COLORS["accent"], linewidth=0.5)
        mean_path = paths.mean(axis=0)
        p5 = np.percentile(paths, 5, axis=0)
        p95 = np.percentile(paths, 95, axis=0)
        ax.plot(mean_path, color=self.COLORS["success"], linewidth=2, label="Mean")
        ax.plot(p5, color=self.COLORS["warning"], linewidth=1, linestyle="--", label="5th percentile")
        ax.plot(p95, color=self.COLORS["warning"], linewidth=1, linestyle="--", label="95th percentile")
        ax.fill_between(range(len(mean_path)), p5, p95, alpha=0.1, color=self.COLORS["warning"])
        ax.set_title(f"Monte Carlo Simulation — {pair}", fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("Weeks")
        ax.set_ylabel("Rate")
        ax.legend(loc="upper left", framealpha=0.8)
        ax.grid(alpha=0.2)
        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / f"monte_carlo_{pair}.png", dpi=150, bbox_inches="tight")
        return fig

    def plot_var_distribution(self, pnl_array, var_levels=None, save=True):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(pnl_array / 1e6, bins=80, color=self.COLORS["secondary"], alpha=0.7,
                edgecolor="white", linewidth=0.3, density=True)
        if var_levels:
            for label, value in var_levels.items():
                ax.axvline(value / 1e6, color=self.COLORS["accent"], linewidth=2,
                           linestyle="--", label=f"{label}: {value:,.0f} TND")
        ax.set_title("Portfolio P&L Distribution", fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("P&L (M TND)")
        ax.set_ylabel("Density")
        ax.legend(loc="upper left", framealpha=0.8)
        ax.grid(alpha=0.2)
        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "var_distribution.png", dpi=150, bbox_inches="tight")
        return fig

    def plot_scenario_waterfall(self, scenario_df, save=True):
        fig, ax = plt.subplots(figsize=(10, 6))
        scenarios = scenario_df["scenario"]
        pnls = scenario_df["total_pnl"]
        colors = [self.COLORS["success"] if p >= 0 else self.COLORS["accent"] for p in pnls]
        bars = ax.barh(scenarios, pnls / 1e6, color=colors, edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, pnls):
            offset = 0.02 * abs(pnls.max() / 1e6) if val >= 0 else -0.02 * abs(pnls.max() / 1e6)
            ax.text(bar.get_width() + offset, bar.get_y() + bar.get_height()/2,
                    f"{val:,.0f}", va="center", fontsize=10, fontweight="bold")
        ax.set_title("Scenario Analysis — P&L Impact", fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("P&L (M TND)")
        ax.axvline(0, color=self.COLORS["text"], linewidth=0.5)
        ax.grid(axis="x", alpha=0.2)
        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "scenario_waterfall.png", dpi=150, bbox_inches="tight")
        return fig

    def plot_fx_rates(self, rates_df, save=True):
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        axes = axes.flatten()
        for idx, col in enumerate(rates_df.columns[:4]):
            ax = axes[idx]
            ax.plot(rates_df.index, rates_df[col], color=self.COLORS["accent"], linewidth=1.5)
            ax.fill_between(rates_df.index, rates_df[col].min(), rates_df[col],
                           alpha=0.1, color=self.COLORS["accent"])
            ax.set_title(col, fontsize=12, fontweight="bold")
            ax.grid(alpha=0.2)
            ax.tick_params(axis="x", rotation=45)
        fig.suptitle("Historical FX Rates", fontsize=16, fontweight="bold", y=1.02)
        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "fx_rates.png", dpi=150, bbox_inches="tight")
        return fig
