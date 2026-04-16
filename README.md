# prediction-market-research

Trade data collection and analysis for Polymarket whale pattern research. Collects live trades from the Polymarket Data API, applies scoring heuristics, and optimizes weights against confirmed whale activity.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

### 1. Collect trades

The Polymarket Data API is a real-time feed — it only serves the most recent ~1000 trades. Historical backfill is not possible through this API. Instead, the collector runs continuously, polling every few seconds and saving new trades to Parquet files.

```bash
# Run continuously until Ctrl+C
pmresearch-backfill

# Run for 1 hour then stop
pmresearch-backfill --duration 3600
```

Leave the collector running in a tmux/screen session to build up your dataset. Trades are saved to date-partitioned Parquet files in `data/trades/`. The collector is resumable — restart it anytime and it picks up where it left off.

**For historical data** (before you started collecting), you'll need:
- **Dune Analytics** (paid): Query `polymarket_polygon.CTFExchange_evt_OrderFilled`
- **Direct Polygon RPC** (free, slow): Event log queries on the CTF Exchange contracts

### 2. Run analysis notebooks

```bash
jupyter lab
```

Open notebooks in order:
1. **01_data_exploration** — understand the dataset
2. **02_whale_identification** — apply scorers and label whales
3. **03_weight_optimization** — find optimal scoring weights

## Related

- [prediction-market-whale-detector](https://github.com/micah-kim/prediction-market-whale-detector) — the real-time monitoring tool whose weights this research informs
