"""Collect trades from the Polymarket Data API.

The Data API is a real-time feed — it only serves the most recent ~1000 trades.
Historical backfill is NOT possible through this API alone. This script runs
as a continuous collector, polling every few seconds and appending new trades
to Parquet files.

For historical data prior to when you start collecting, you'll need either:
- Dune Analytics (paid): polymarket_polygon.CTFExchange_evt_OrderFilled
- Direct Polygon RPC (free but slow): event log queries on the CTF Exchange contracts
"""

from __future__ import annotations

import asyncio
import json
import logging
import signal
from datetime import UTC, datetime
from pathlib import Path

import click
from tqdm import tqdm

from pmresearch.client import DataAPIClient
from pmresearch.models import TradeRecord
from pmresearch.storage import write_batch

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    "data_dir": "data/trades",
    "state_file": "data/state/cursor.json",
    "rate_limit": 15.0,
    "page_size": 1000,
    "batch_write_size": 5_000,
    "poll_interval": 5,
    "base_url": "https://data-api.polymarket.com",
}


def _load_config(config_path: str | None) -> dict:
    """Load config from TOML file, falling back to defaults."""
    cfg = dict(DEFAULT_CONFIG)

    path = Path(config_path) if config_path else Path("config.toml")

    if path.exists():
        import tomllib

        with open(path, "rb") as f:
            raw = tomllib.load(f)

        backfill = raw.get("collector", raw.get("backfill", {}))
        api = raw.get("api", {})
        for k, v in backfill.items():
            cfg[k] = v
        if "base_url" in api:
            cfg["base_url"] = api["base_url"]

    return cfg


def _load_state(state_file: Path) -> dict:
    """Load collector state."""
    if state_file.exists():
        with open(state_file) as f:
            return json.load(f)
    return {}


def _save_state(
    state_file: Path,
    seen_hashes: set[str],
    total_collected: int,
) -> None:
    """Save collector state atomically."""
    state_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_file.with_suffix(".tmp")
    # Only save the most recent hashes to avoid unbounded growth
    if len(seen_hashes) > 10_000:
        recent = sorted(seen_hashes)[-10_000:]
    else:
        recent = sorted(seen_hashes)
    with open(tmp, "w") as f:
        json.dump(
            {
                "total_collected": total_collected,
                "seen_hashes_count": len(seen_hashes),
                "recent_hashes": recent,
                "updated_at": datetime.now(UTC).isoformat(),
            },
            f,
        )
    tmp.rename(state_file)


async def _run_collector(cfg: dict, duration: int | None) -> None:
    """Continuous trade collector — polls and appends new trades."""
    data_dir = Path(cfg["data_dir"])
    state_file = Path(cfg["state_file"])
    page_size = cfg["page_size"]
    batch_size = cfg["batch_write_size"]
    poll_interval = cfg["poll_interval"]

    # Load state
    state = _load_state(state_file)
    total_collected = state.get("total_collected", 0)
    seen_hashes: set[str] = set(state.get("recent_hashes", []))

    click.echo(
        f"Starting trade collector (poll every {poll_interval}s, "
        f"page size {page_size})"
    )
    if total_collected > 0:
        click.echo(f"Resuming — {total_collected:,} trades collected previously")

    # Shutdown handling
    shutdown = asyncio.Event()

    def handle_signal(*_: object) -> None:
        click.echo("\nShutting down...")
        shutdown.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, handle_signal)

    start_time = asyncio.get_event_loop().time()
    buffer: list[TradeRecord] = []
    new_this_session = 0

    pbar = tqdm(
        initial=total_collected,
        unit=" trades",
        desc="Collecting",
        dynamic_ncols=True,
    )

    async with DataAPIClient(
        base_url=cfg["base_url"],
        rate=cfg["rate_limit"],
    ) as client:
        while not shutdown.is_set():
            try:
                raw = await client.fetch_trades(limit=page_size)
            except Exception as exc:
                logger.error("Fetch failed: %s", exc)
                await asyncio.sleep(poll_interval)
                continue

            if not raw:
                await asyncio.sleep(poll_interval)
                continue

            # Deduplicate against seen hashes
            new_count = 0
            for item in raw:
                tx_hash = item.get("transactionHash", "")
                if not tx_hash or tx_hash in seen_hashes:
                    continue

                try:
                    record = TradeRecord.from_api(item)
                    buffer.append(record)
                    seen_hashes.add(tx_hash)
                    new_count += 1
                except (KeyError, ValueError) as exc:
                    logger.debug("Skipping malformed trade: %s", exc)

            if new_count > 0:
                total_collected += new_count
                new_this_session += new_count
                pbar.update(new_count)
                pbar.set_description(
                    f"Collecting ({new_this_session:,} new)"
                )

            # Flush buffer
            if len(buffer) >= batch_size:
                write_batch(buffer, data_dir)
                _save_state(state_file, seen_hashes, total_collected)
                buffer.clear()

            # Check duration limit
            if duration:
                elapsed = asyncio.get_event_loop().time() - start_time
                if elapsed >= duration:
                    break

            # Wait before next poll
            try:
                await asyncio.wait_for(
                    shutdown.wait(), timeout=poll_interval,
                )
                break  # shutdown was set
            except TimeoutError:
                pass

    # Flush remaining
    if buffer:
        write_batch(buffer, data_dir)
    _save_state(state_file, seen_hashes, total_collected)

    pbar.close()
    click.echo(
        f"\nCollection stopped: {new_this_session:,} new trades this session, "
        f"{total_collected:,} total, data in {data_dir}/",
    )


@click.command()
@click.option(
    "--duration",
    type=int,
    default=None,
    help="Run for N seconds then stop. Omit to run until Ctrl+C.",
)
@click.option(
    "--config",
    "config_path",
    type=str,
    default=None,
    help="Path to config.toml.",
)
def main(duration: int | None, config_path: str | None) -> None:
    """Collect trades from the Polymarket Data API.

    Runs as a continuous collector, polling every few seconds
    and saving new trades to date-partitioned Parquet files.
    Press Ctrl+C to stop gracefully.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    cfg = _load_config(config_path)
    asyncio.run(_run_collector(cfg, duration))


if __name__ == "__main__":
    main()
