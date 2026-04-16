"""Known whale market patterns from case studies.

These serve as ground-truth labels for weight optimization.
Market-level patterns provide a starting point; specific wallet
addresses should be added as you identify them during analysis.
"""

from __future__ import annotations

from fnmatch import fnmatch

import pandas as pd

# Known whale markets with confirmed insider/whale activity.
# Each entry defines a market pattern and the time window of suspicious activity.
KNOWN_WHALE_MARKETS: list[dict] = [
    {
        "name": "2024 US Presidential Election",
        "slug_patterns": [
            "presidential-election-winner-2024*",
            "*trump*president*",
            "will-donald-trump-win*",
        ],
        "date_range": ("2024-10-01", "2024-11-06"),
        "signals": ["trade_size", "coordination"],
        "description": (
            "Four accounts staked >$30M on Trump. "
            "Coordinated large trades pushed odds to 60/40."
        ),
    },
    {
        "name": "Venezuela Leadership Change",
        "slug_patterns": [
            "*maduro*",
            "*venezuela*",
        ],
        "date_range": ("2026-01-01", "2026-01-31"),
        "signals": ["account_age", "timing", "trade_size"],
        "description": (
            "New accounts collectively bet on Maduro's ouster. "
            "One account profited ~$400K. Brand-new wallets, perfect timing."
        ),
    },
    {
        "name": "Iran Ceasefire",
        "slug_patterns": [
            "*iran*ceasefire*",
            "*iran*peace*",
        ],
        "date_range": ("2026-04-01", "2026-04-08"),
        "signals": [
            "account_age", "timing", "coordination",
            "trade_size", "probability",
        ],
        "description": (
            "Dozens of fresh wallets placed large Yes bets. "
            "One trade: ~$72K at $0.088/share (11% probability)."
        ),
    },
    {
        "name": "War Bets Cluster",
        "slug_patterns": [
            "*iran*attack*",
            "*iran*strike*",
        ],
        "date_range": ("2025-10-01", "2026-03-01"),
        "signals": ["win_rate", "coordination", "account_age", "timing"],
        "description": (
            "~36 linked wallets made identical geopolitical bets. "
            "100% win rate, earned $1.35M across Iran predictions."
        ),
    },
]

# Known whale wallet addresses.
# Add addresses as you identify them during analysis.
KNOWN_WHALE_WALLETS: dict[str, str] = {
    # "0xABC...": "case_study_name",
}


def label_trades(df: pd.DataFrame) -> pd.Series:
    """Label trades that match known whale market patterns.

    Returns a boolean Series where True indicates the trade
    falls within a known whale market's slug pattern and date range.

    This is a coarse label — not every trade in these markets is
    a whale trade. Use scorer outputs to narrow down within
    labeled windows.
    """
    labels = pd.Series(False, index=df.index, name="is_whale_market")

    for market in KNOWN_WHALE_MARKETS:
        date_start, date_end = market["date_range"]

        # Match slug patterns
        slug_match = pd.Series(False, index=df.index)
        for pattern in market["slug_patterns"]:
            slug_match |= df["slug"].apply(
                lambda s, p=pattern: fnmatch(s, p),
            )

        # Match date range
        date_match = (df["trade_date"] >= date_start) & (
            df["trade_date"] <= date_end
        )

        labels |= slug_match & date_match

    # Also label by known wallet addresses
    if KNOWN_WHALE_WALLETS:
        wallet_match = df["proxy_wallet"].isin(KNOWN_WHALE_WALLETS)
        labels |= wallet_match

    return labels
