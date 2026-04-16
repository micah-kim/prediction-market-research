# CLAUDE.md

## Project Overview

Polymarket whale pattern research — one-time historical trade analysis to identify what metrics correlate with confirmed whale/insider activity. Findings (optimized scoring weights) feed back into the [whale detector](https://github.com/micah-kim/prediction-market-whale-detector).

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pmresearch-backfill --help    # backfill historical trades
jupyter lab                    # run analysis notebooks
```

## Architecture

Collection pipeline: Data API polling -> deduplication -> Parquet files (date-partitioned) -> DuckDB views -> pandas analysis.

The Data API is a real-time feed (no historical backfill). The collector runs continuously to build up the dataset over time.

Key modules in `src/pmresearch/`:
- `client.py` — Rate-limited async HTTP client for Polymarket Data API
- `models.py` — TradeRecord dataclass for Parquet serialization
- `storage.py` — Parquet read/write + DuckDB query layer
- `backfill.py` — Click CLI continuous trade collector (polls every 5s)
- `scorers.py` — Vectorized DataFrame versions of whale detector's 6 scorers
- `labels.py` — Known whale market patterns from case studies

## Notebooks (run in order)

1. `01_data_exploration.ipynb` — Dataset shape, distributions, quality checks
2. `02_whale_identification.ipynb` — Apply scorers, label known whales, deep dives
3. `03_weight_optimization.ipynb` — Scorer correlation, weight grid search, recommendations

## Data

The `data/` directory is gitignored. Start collecting:
```bash
pmresearch-backfill              # run until Ctrl+C
pmresearch-backfill --duration 3600  # run for 1 hour
```
