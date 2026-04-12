# Raw demand data

Place weekly demand history here as CSV.

## Expected schema

| Column       | Description                          |
|-------------|--------------------------------------|
| `STORE_SKU` | Unique series id (store × SKU)       |
| `DATE`      | Week start date (Monday-aligned)     |
| `UNITS`     | Demand / sales units for the week    |

Optional columns are ignored by the default pipeline.

## Original project

The legacy notebook used `ts_demand_forecasting_train.csv` with the same columns. Copy that file to:

`data/raw/demand_weekly.csv`

## Demo mode

If the file is missing, run:

```bash
python experiments/generate_demo_data.py
```

Then run the pipeline (see root README).
