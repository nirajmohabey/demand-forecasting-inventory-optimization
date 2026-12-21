# Demand Forecasting and Inventory Optimization

Use weekly demand to compare forecasts and reorder policies. The inventory simulation reports cost, stockouts, and service level for each policy.

---

## Business impact (simulated, test window)

Outputs are **dollar-style proxies** from your config (`unit_holding_cost_per_week`, `unit_stockout_cost`), not audited P&L. They are comparable **across policies** on the same demand path.

After `python -m src.cli`, open `data/processed/business_impact.json`. You will see:

| Lens | What it answers |
|------|------------------|
| **Stockout exposure** | Total **stockout units** and **stockout cost** under each policy |
| **Working capital / storage** | **Holding cost** proxy (average on-hand × weekly carrying rate) |
| **Service** | **Fill rate** = demand fulfilled from on-hand ÷ total demand |
| **Stress** | Same comparison under **longer lead times** in `simulation_summary.json` |

**Illustrative run (bundled demo data):** MSTL beat simpler models on **forecast error**, but the **MSTL-informed reorder policy** did not beat the **historic-mean policy** on **total simulated cost** on that path—about **+0.9%** total inventory cost vs baseline, with **~0.03 pp** lower mean service level. That mismatch is the point (see **Key insight** below).

---

## Forecast performance (rolling cross-validation)

Models are compared on **train + validation** with the **same** rolling-origin CV. **Test** is held out for inventory simulation only.

| Model | MAE | SMAPE (%) | Bias |
|-------|-----|-----------|------|
| **MSTL** | ~6.05 | ~11.4 | ~0.15 |
| **HistoricAverage** | ~6.32 | ~12.0 | ~0.48 |
| **SeasonalNaive** | ~10.45 | ~19.5 | ~2.14 |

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

**Better forecasts do not automatically yield better business outcomes.**

Here, **μ** for the reorder point comes from either **historical average demand** (baseline) or **MSTL point forecasts** (treatment). **Safety stock** still uses **historical weekly σ** for both—so the system isolates “better **mean** estimate” without joint **decision optimization** (lot size, (s,S), risk measure, service target, etc.). On the demo path, a slightly different **μ** shifted **ROP** and **order timing** enough that **total cost moved the wrong way** despite lower **MAE**.

**What that demonstrates:** production-grade impact requires **forecasting + decision design + evaluation on the operating metric**, not leaderboard accuracy alone.

---

## Model and policy comparison

| Dimension | Baseline | Treatment |
|-----------|----------|-----------|
| **Demand forecast for μ** | Historic average over history | Mean of MSTL multi-step forecasts |
| **Safety stock σ** | Historical weekly std (both) | Same |
| **Reorder rule** | ROP = μ×L + z·σ·√L | Same formula, different μ |
| **Simulation** | Same test demand, same costs, same starting inventory | Same |

**SeasonalNaive** and **HistoricAverage** appear in the **forecast** table; the **policy A/B** in `business_impact.json` is **HistoricAverage-μ vs MSTL-μ** to keep the story sharp.

---

## Limitations (intentional scope)

- **Simulated economics** — costs are **parameters**, not fitted from finance.
- **Simplified policy** — single ROP trigger and heuristic lot size; no **joint optimization**, **multi-echelon**, or **MOQ**.
- **Gaussian safety stock** — teaching-grade; real networks use **empirical** or **quantile** targets.
- **Batch / offline** — no live API, registry, or monitoring.
- **Data** — one CSV; **archive/** holds the legacy notebook for reference only.

---

## How to run

```bash
pip install -r requirements.txt
python -m src.cli
# equivalent: python -m src   |   python experiments/run_end_to_end.py
```

- Input: `data/raw/demand_weekly.csv` (see `data/raw/README.md`). Missing file → **demo data** is generated.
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
