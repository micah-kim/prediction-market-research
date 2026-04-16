"""Parquet storage and DuckDB query layer for trade data."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pmresearch.models import TradeRecord

# Schema for trade Parquet files
TRADE_SCHEMA = pa.schema([
    ("proxy_wallet", pa.string()),
    ("side", pa.string()),
    ("asset", pa.string()),
    ("condition_id", pa.string()),
    ("size", pa.float64()),
    ("price", pa.float64()),
    ("timestamp", pa.int64()),
    ("title", pa.string()),
    ("slug", pa.string()),
    ("event_slug", pa.string()),
    ("outcome", pa.string()),
    ("outcome_index", pa.int32()),
    ("pseudonym", pa.string()),
    ("transaction_hash", pa.string()),
    ("usdc_value", pa.float64()),
    ("trade_date", pa.string()),
])


def write_batch(records: list[TradeRecord], data_dir: Path) -> int:
    """Write a batch of trades to date-partitioned Parquet files.

    Groups records by trade_date, writes one file per date.
    Deduplicates by transaction_hash within each date file.

    Returns the total number of records written.
    """
    data_dir.mkdir(parents=True, exist_ok=True)

    # Group by date
    by_date: dict[str, list[dict]] = {}
    for rec in records:
        d = rec.to_dict()
        by_date.setdefault(d["trade_date"], []).append(d)

    total_written = 0
    for date_str, rows in by_date.items():
        file_path = data_dir / f"{date_str}.parquet"
        new_df = pd.DataFrame(rows)

        if file_path.exists():
            existing_df = pd.read_parquet(file_path)
            combined = pd.concat([existing_df, new_df], ignore_index=True)
            combined = combined.drop_duplicates(
                subset="transaction_hash", keep="first",
            )
        else:
            combined = new_df.drop_duplicates(
                subset="transaction_hash", keep="first",
            )

        table = pa.Table.from_pandas(combined, schema=TRADE_SCHEMA)
        pq.write_table(table, file_path, compression="snappy")
        total_written += len(combined)

    return total_written


def get_duckdb_connection(data_dir: Path) -> duckdb.DuckDBPyConnection:
    """Return a DuckDB connection with a 'trades' view over all Parquet files.

    Usage:
        conn = get_duckdb_connection(Path("data/trades"))
        df = conn.execute("SELECT * FROM trades LIMIT 10").df()
    """
    conn = duckdb.connect(":memory:")
    parquet_glob = str(data_dir / "*.parquet")
    conn.execute(f"""
        CREATE OR REPLACE VIEW trades AS
        SELECT * FROM read_parquet('{parquet_glob}')
    """)
    return conn


def query_df(
    conn: duckdb.DuckDBPyConnection,
    sql: str,
) -> pd.DataFrame:
    """Execute SQL against the DuckDB connection and return a DataFrame."""
    return conn.execute(sql).df()
