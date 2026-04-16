"""Async HTTP client with rate limiting for Polymarket Data API."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DATA_API_BASE = "https://data-api.polymarket.com"


class RateLimiter:
    """Simple token-bucket rate limiter."""

    def __init__(self, rate: float, burst: int | None = None) -> None:
        self._rate = rate
        self._burst = burst or int(rate * 2)
        self._tokens = float(self._burst)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
            self._last_refill = now

            if self._tokens < 1:
                wait = (1 - self._tokens) / self._rate
                await asyncio.sleep(wait)
                self._tokens = 0
            else:
                self._tokens -= 1


class DataAPIClient:
    """Async HTTP client for the Polymarket Data API with rate limiting."""

    def __init__(
        self,
        base_url: str = DATA_API_BASE,
        rate: float = 15.0,
    ) -> None:
        self._base_url = base_url
        self._http = httpx.AsyncClient(timeout=30.0)
        self._limiter = RateLimiter(rate=rate)

    async def close(self) -> None:
        await self._http.aclose()

    async def fetch_trades(
        self,
        after: int | None = None,
        limit: int = 100,
        max_retries: int = 3,
    ) -> list[dict[str, Any]]:
        """Fetch a page of trades from the Data API.

        Returns a list of raw trade dicts. Empty list if no data.
        """
        url = f"{self._base_url}/trades"
        params: dict[str, Any] = {"limit": limit}
        if after is not None:
            params["after"] = after

        for attempt in range(max_retries + 1):
            await self._limiter.acquire()
            try:
                response = await self._http.get(url, params=params)
                if response.status_code == 429:
                    wait = min(2**attempt + 0.5, 30)
                    logger.warning(
                        "Rate limited, retrying in %.1fs", wait,
                    )
                    await asyncio.sleep(wait)
                    continue
                response.raise_for_status()
                data = response.json()
                if isinstance(data, list):
                    return data
                return []
            except httpx.HTTPStatusError:
                if attempt == max_retries:
                    raise
                wait = 2**attempt
                logger.warning(
                    "HTTP error, retrying in %ds", wait,
                )
                await asyncio.sleep(wait)
            except httpx.RequestError as exc:
                if attempt == max_retries:
                    raise
                wait = 2**attempt
                logger.warning(
                    "Request error: %s, retrying in %ds", exc, wait,
                )
                await asyncio.sleep(wait)

        return []

    async def __aenter__(self) -> DataAPIClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()
