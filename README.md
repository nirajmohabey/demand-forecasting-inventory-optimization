# Demand Forecasting and Inventory Optimization

Use weekly demand to compare forecasts and reorder policies. The inventory simulation reports cost, stockouts, and service level for each policy.

---

## Business impact (simulated, test window)

Outputs are **dollar-style proxies** from your config (`unit_holding_cost_per_week`, `unit_stockout_cost`), not audited P&L. They are comparable **across policies** on the same demand path.

After `python -m src.cli`, open `data/processed/business_impact.json`. You will see:

| Lens | What it answers |
|------|------------------|
| **Stockout exposure** | Total **stockout units** and **stockout cost** under each policy |
| **Working capital / storage** | **Holding cost** proxy (sum of end-of-week inventory × weekly carrying rate) |
| **Service** | **Fill rate** = demand fulfilled from on-hand ÷ total demand |
| **Stress** | Same comparison under **longer lead times** in `simulation_summary.json` |

With the default 12-series synthetic example, the MSTL policy costs **3.57% more** than the historical mean, at the same service level (99.1%). The historical mean also has the lowest rolling forecast error, so MSTL needs more safety stock. These figures describe one simulation.

An earlier version reported MSTL as 3.87% cheaper. It gave both policies the same safety stock, taken from the spread of demand, which hid that MSTL's forecasts were less accurate. It also kept one forecast for the whole test period.

---

## Forecast performance (rolling cross-validation)

Models are compared on **train + validation** with the **same** rolling-origin CV. **Test** is held out for inventory simulation only.

| Model | MAE | SMAPE (%) | Bias |
|-------|-----|-----------|------|
| **MSTL** | 8.84 | 16.88 | 0.87 |
| **HistoricAverage** | 6.48 | 12.38 | 0.85 |
| **SeasonalNaive** | 10.45 | 19.58 | 2.25 |

*(Figures from demo data; your `metrics_comparison.csv` is source of truth after each run.)*

---

## The problem

**Inventory decision-making under uncertainty:** you must decide **when** and **how much** to replenish while **demand is random**, **lead time is uncertain**, and **carrying cost** trades off against **stockouts**. A forecast is an **input** to that decision—not the decision itself.

---

## The solution

| Layer | Role |
|-------|------|
| **Forecasting** | HistoricAverage, SeasonalNaive, MSTL (+ AutoARIMA trend) with shared CV |
| **Decision policy** | Reorder point: expected demand over lead time + **safety stock** (normal approx., configurable **z**) |
| **Simulation** | Weekly review, **lost sales**, orders when **inventory position** (on-hand + on-order) **falls below ROP**, fixed lead-time lag |
| **Business impact** | Aggregate holding + stockout cost and service level; baseline vs MSTL-based **μ** for ROP |

---

## Architecture

```mermaid
flowchart LR
  A[Data CSV] --> B[Forecasting CV]
  B --> C[Decision policy ROP]
  C --> D[Inventory simulation]
  D --> E[Business impact JSON]
```

Plain-text equivalent:

**Data → Forecasting → Decision policy → Simulation → Business impact**

---

## Key insight (read this)

**A forecast is worth its error, not its sophistication.** Safety stock pays for what the forecast gets wrong, so a more complex model with a larger error costs more to run.

Each series gets a fixed lot before simulation. With no configured quantity, the lot is twice the nominal lead time times mean weekly demand from training and validation, with a minimum of one unit. Both policies and all lead-time scenarios use that same lot. See `order_quantity` in `inventory_decisions.csv`. The reorder point varies by policy and is refreshed at the end of every test week, from demand known by then. Inventory uses actual demand only as each test week arrives.

Training and validation end dates are inclusive. The default split uses 84 training weeks, 18 validation weeks and 18 test weeks. For failed cross-validation or missing, invalid or duplicate MSTL forecasts, the CLI exits with an error and writes a failed status to the impact and simulation JSON files. Check those before using CSVs from a prior run. A null percentage means the baseline was zero.

**What that demonstrates:** production-grade impact requires **forecasting + decision design + evaluation on the operating metric**, not leaderboard accuracy alone.

---

## Model and policy comparison

| Dimension | Baseline | Treatment |
|-----------|----------|-----------|
| **Demand forecast for μ** | Historic average of all weeks so far | Mean MSTL forecast for the lead-time weeks |
| **Safety stock σ** | Its own forecast error (RMSE in cross-validation) | Its own forecast error |
| **Refresh** | Every week | Every week |
| **Reorder rule** | ROP = μ×L + z·σ·√L | Same formula, different μ and σ |
| **Simulation** | Same test demand, same costs, same starting inventory | Same |

**SeasonalNaive** and **HistoricAverage** appear in the **forecast** table; the **policy A/B** in `business_impact.json` is **HistoricAverage-μ vs MSTL-μ** to keep the story sharp.

---

## Limitations (intentional scope)

- **Simulated economics** — costs are **parameters**, not fitted from finance.
- **Simplified policy** — single ROP trigger and heuristic lot size; no **joint optimization**, **multi-echelon**, or **MOQ**.
- **Gaussian safety stock** — teaching-grade; real networks use **empirical** or **quantile** targets.
- **Batch / offline** — no live API, registry, or monitoring.
- **Data** — one CSV; **archive/** holds the legacy notebook for reference only. Its low forecast errors use statistics of the week being predicted, so do not quote them.

---

## How to run

```bash
pip install -r requirements.txt
python -m src.cli
# equivalent: python -m src   |   python experiments/run_end_to_end.py
```

- Input: `data/raw/demand_weekly.csv` (see `data/raw/README.md`). Only the default missing file triggers demo generation. A missing custom path is an error.
- Config: `configs/default.yaml` (splits, horizon, CV, costs, lead times, **z**).
- Tests: `pip install pytest && pytest -q`
- In decision and metric CSVs, a leading apostrophe marks text that begins with a spreadsheet operator, whitespace or control character. Source identifiers and numeric values remain unchanged during forecasting.

---

## Repository layout

```text
configs/        YAML — single source of parameters
data/raw|processed/   inputs + generated metrics / decisions / JSON
forecasting/    StatsForecast models
decision/       ROP, safety stock, simulation, impact aggregation
evaluation/     MAE, SMAPE, bias
experiments/    demo data + script entry
src/            load, split, pipeline, CLI
tests/
archive/        superseded notebook
```

---

## Data

Use your own weekly panel or public benchmarks. Do not commit sensitive operational data.
