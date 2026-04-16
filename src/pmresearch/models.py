"""Trade record model for Parquet serialization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any


@dataclass(slots=True)
class TradeRecord:
    """A single trade from the Polymarket Data API, ready for Parquet storage."""

    proxy_wallet: str
    side: str  # "BUY" or "SELL"
    asset: str
    condition_id: str
    size: float
    price: float
    timestamp: int  # unix epoch
    title: str
    slug: str
    event_slug: str
    outcome: str
    outcome_index: int
    pseudonym: str
    transaction_hash: str
    usdc_value: float  # size * price
    trade_date: str  # YYYY-MM-DD for partitioning

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> TradeRecord:
        """Create a TradeRecord from a raw Data API response dict."""
        size = float(data.get("size", 0))
        price = float(data.get("price", 0))
        timestamp = int(data.get("timestamp", 0))
        trade_date = datetime.fromtimestamp(
            timestamp, tz=UTC,
        ).strftime("%Y-%m-%d")

        return cls(
            proxy_wallet=data.get("proxyWallet", ""),
            side=data.get("side", ""),
            asset=data.get("asset", ""),
            condition_id=data.get("conditionId", ""),
            size=size,
            price=price,
            timestamp=timestamp,
            title=data.get("title", ""),
            slug=data.get("slug", ""),
            event_slug=data.get("eventSlug", ""),
            outcome=data.get("outcome", ""),
            outcome_index=int(data.get("outcomeIndex", 0)),
            pseudonym=data.get("pseudonym", data.get("name", "")),
            transaction_hash=data.get("transactionHash", ""),
            usdc_value=size * price,
            trade_date=trade_date,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to a flat dict for DataFrame/Parquet conversion."""
        return {
            "proxy_wallet": self.proxy_wallet,
            "side": self.side,
            "asset": self.asset,
            "condition_id": self.condition_id,
            "size": self.size,
            "price": self.price,
            "timestamp": self.timestamp,
            "title": self.title,
            "slug": self.slug,
            "event_slug": self.event_slug,
            "outcome": self.outcome,
            "outcome_index": self.outcome_index,
            "pseudonym": self.pseudonym,
            "transaction_hash": self.transaction_hash,
            "usdc_value": self.usdc_value,
            "trade_date": self.trade_date,
        }
