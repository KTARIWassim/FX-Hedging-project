# FX Risk Management & Hedging Toolkit

A Python-based toolkit for analyzing foreign exchange exposures, simulating currency movements, and evaluating hedging strategies — inspired by real-world risk management work at a major Tunisian industrial group.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

---

## Overview

Managing FX risk is critical for multinational corporations exposed to volatile currency pairs. This toolkit provides:

- **Exposure Analysis** — Map and quantify currency exposures across business units
- **Hedging Simulation** — Compare forward contracts, options, and natural hedging strategies
- **Monte Carlo VaR** — Estimate Value-at-Risk on unhedged and hedged portfolios
- **Scenario Analysis** — Stress-test P&L under custom macro scenarios
- **Visualization** — Generate dashboards with exposure breakdowns, hedge ratios, and P&L distributions

## Project Structure

```
fx-hedging-toolkit/
├── data/
│   ├── fx_rates.csv              # Historical FX rate data
│   └── exposures.csv             # Company FX exposure positions
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Load and preprocess market data
│   ├── exposure_engine.py        # Exposure mapping and aggregation
│   ├── hedging_strategies.py     # Forward, option, and natural hedging
│   ├── monte_carlo.py            # Monte Carlo simulation engine
│   ├── var_calculator.py         # Value-at-Risk computation
│   ├── scenario_analysis.py      # Stress testing and scenario engine
│   └── visualization.py          # Charts and dashboards
├── notebooks/
│   └── fx_hedging_analysis.ipynb # Full walkthrough notebook
├── tests/
│   └── test_hedging.py           # Unit tests
├── outputs/                      # Generated charts and reports
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
git clone https://github.com/wassimktari/fx-hedging-toolkit.git
cd fx-hedging-toolkit
pip install -r requirements.txt
python -m src.exposure_engine
```

Or explore the Jupyter notebook:

```bash
jupyter notebook notebooks/fx_hedging_analysis.ipynb
```

## Key Features

### Exposure Mapping

Aggregate net FX exposures by currency pair, business unit, and maturity bucket. Identify concentration risks and natural offsets.

### Hedging Strategy Comparison

Evaluate the cost-effectiveness of:
- **Forward contracts** — lock in rates, eliminate downside (and upside)
- **FX options** — pay a premium for downside protection with upside participation
- **Natural hedging** — match revenue and cost currencies to reduce net exposure

### Monte Carlo Value-at-Risk

Simulate thousands of FX rate paths using Geometric Brownian Motion to estimate portfolio VaR at configurable confidence levels (95%, 99%).

### Scenario & Stress Testing

Define custom macro scenarios (e.g., EUR/TND +15%, USD/TND -10%) and measure the impact on group-level P&L and cash flows.

## Sample Output

Running the full pipeline produces:

- Exposure heatmap by currency and business unit
- Hedge ratio optimization curve
- VaR distribution (hedged vs. unhedged)
- Scenario P&L waterfall chart

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| NumPy / SciPy | Numerical computation |
| Pandas | Data manipulation |
| Matplotlib / Seaborn | Visualization |
| Jupyter | Interactive analysis |

## Context

This project is based on my internship at **Délice Holding** (Tunis), where I analyzed FX exposures across the group's import/export operations and designed hedging strategies to protect margins against EUR/TND and USD/TND volatility.

## License

MIT License — see [LICENSE](LICENSE) for details.

## Author

**Wassim Ktari**
- Portfolio: [wassimktari.com](https://wassimktari.com)
- LinkedIn: [/in/wassimktari](https://linkedin.com/in/wassimktari)
- Email: wassim.ktari23@gmail.com
