"""Vectorized DataFrame versions of the whale detector's 6 scorers.

Each function takes a pandas DataFrame of trades and returns a Series
of scores (0.0 to 1.0). Same formulas and thresholds as the whale
detector so that weight findings transfer directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def score_trade_size(
    df: pd.DataFrame,
    absolute_threshold: float = 10_000.0,
    z_score_threshold: float = 3.0,
) -> pd.Series:
    """Score each trade by USDC size.

    Method 1: absolute threshold (>= threshold -> 1.0)
    Method 2: z-score per market (groupby condition_id)
    Returns max(method1, method2), clipped to [0, 1].
    """
    # Method 1: absolute
    absolute = (df["usdc_value"] >= absolute_threshold).astype(float)

    # Method 2: z-score per market
    market_stats = df.groupby("condition_id")["usdc_value"].agg(["mean", "std"])
    merged = df[["condition_id", "usdc_value"]].merge(
        market_stats, left_on="condition_id", right_index=True, how="left",
    )
    z_scores = np.where(
        merged["std"] > 0,
        (merged["usdc_value"] - merged["mean"]) / merged["std"],
        0.0,
    )
    z_normalized = np.clip(np.maximum(z_scores, 0) / z_score_threshold, 0, 1)

    return pd.Series(
        np.clip(np.maximum(absolute.values, z_normalized), 0, 1),
        index=df.index,
        name="score_trade_size",
    )


def score_timing(
    df: pd.DataFrame,
    market_end_dates: dict[str, int],
    window_hours: float = 24.0,
    minority_price_threshold: float = 0.35,
) -> pd.Series:
    """Score each trade by proximity to market resolution.

    Args:
        df: Trades DataFrame.
        market_end_dates: Mapping of condition_id -> end timestamp (unix).
        window_hours: Hours before resolution to flag.
        minority_price_threshold: Price below which outcome is "minority".
    """
    # Map end dates
    end_ts = df["condition_id"].map(market_end_dates)

    # Hours to end
    hours_to_end = (end_ts - df["timestamp"]) / 3600.0

    # Proximity: 1.0 at resolution, 0.0 at window edge
    proximity = np.clip(1.0 - hours_to_end / window_hours, 0, 1)

    # Zero out trades outside window or after resolution
    proximity = np.where(
        (hours_to_end > 0) & (hours_to_end <= window_hours),
        proximity,
        0.0,
    )

    # Minority multiplier
    minority_mult = np.where(
        df["price"] < minority_price_threshold, 1.5, 1.0,
    )

    return pd.Series(
        np.clip(proximity * minority_mult, 0, 1),
        index=df.index,
        name="score_timing",
    )


def score_account_age(
    df: pd.DataFrame,
    new_wallet_days: float = 7.0,
    min_trades_for_established: int = 10,
    min_markets_for_diverse: int = 3,
) -> pd.Series:
    """Score each trade by wallet freshness.

    Three sub-scores averaged:
    1. Age: days since wallet's first trade
    2. Activity: total trade count for wallet
    3. Diversity: unique markets traded

    Each trade is scored relative to what the wallet looked like
    at the time of the trade (cumulative stats up to that point).
    """
    df_sorted = df.sort_values("timestamp")

    # Wallet first-seen timestamp (global, not cumulative, for simplicity)
    first_seen = df_sorted.groupby("proxy_wallet")["timestamp"].transform("first")
    age_days = (df_sorted["timestamp"] - first_seen) / 86400.0
    age_score = np.where(
        age_days < new_wallet_days,
        np.clip(1.0 - age_days / new_wallet_days, 0, 1),
        0.0,
    )

    # Cumulative trade count per wallet
    trade_count = df_sorted.groupby("proxy_wallet").cumcount()
    activity_score = np.where(
        trade_count < min_trades_for_established,
        np.clip(1.0 - trade_count / min_trades_for_established, 0, 1),
        0.0,
    )

    # Unique markets per wallet (global for simplicity)
    unique_markets = df_sorted.groupby("proxy_wallet")["condition_id"].transform(
        "nunique",
    )
    diversity_score = np.where(
        unique_markets < min_markets_for_diverse,
        np.clip(1.0 - unique_markets / min_markets_for_diverse, 0, 1),
        0.0,
    )

    combined = (age_score + activity_score + diversity_score) / 3.0

    # Re-index to match original df order
    result = pd.Series(combined, index=df_sorted.index, name="score_account_age")
    return result.reindex(df.index)


def score_win_rate(
    df: pd.DataFrame,
    resolutions: dict[str, str],
    min_resolved_trades: int = 5,
) -> pd.Series:
    """Score each trade by wallet's win rate on resolved markets.

    Args:
        df: Trades DataFrame.
        resolutions: Mapping of condition_id -> winning outcome.
        min_resolved_trades: Minimum resolved trades to score a wallet.
    """
    # Determine which trades are in resolved markets and which won
    winning_outcome = df["condition_id"].map(resolutions)
    is_resolved = winning_outcome.notna()
    is_winner = (df["outcome"] == winning_outcome) & is_resolved

    # Per-wallet stats on resolved trades only
    resolved_df = df[is_resolved].copy()
    resolved_df["won"] = is_winner[is_resolved]

    wallet_stats = resolved_df.groupby("proxy_wallet").agg(
        resolved_count=("won", "count"),
        win_count=("won", "sum"),
        avg_price=("price", "mean"),
    )

    # Score: flag wallets with low avg price (betting on long shots)
    # and sufficient resolved trades
    wallet_stats["score"] = np.where(
        (wallet_stats["resolved_count"] >= min_resolved_trades)
        & (wallet_stats["avg_price"] < 0.20),
        np.clip((0.20 - wallet_stats["avg_price"]) / 0.20, 0, 1)
        * np.clip(
            wallet_stats["resolved_count"] / (min_resolved_trades * 4), 0, 1,
        ),
        0.0,
    )

    # Map back to trades
    scores = df["proxy_wallet"].map(wallet_stats["score"]).fillna(0.0)
    return pd.Series(
        np.clip(scores.values, 0, 1),
        index=df.index,
        name="score_win_rate",
    )


def score_probability(
    df: pd.DataFrame,
    low_prob_threshold: float = 0.15,
    size_amplifier_usd: float = 1000.0,
) -> pd.Series:
    """Score each trade by probability extremity.

    Only scores BUY trades at price < threshold.
    score = price_extremity * (0.5 + 0.5 * size_factor)
    """
    is_buy = df["side"] == "BUY"
    is_low_prob = df["price"] < low_prob_threshold

    price_score = np.where(
        is_buy & is_low_prob,
        (low_prob_threshold - df["price"]) / low_prob_threshold,
        0.0,
    )

    size_factor = np.clip(df["usdc_value"] / size_amplifier_usd, 0, 1)

    raw = price_score * (0.5 + 0.5 * size_factor)

    return pd.Series(
        np.clip(raw, 0, 1),
        index=df.index,
        name="score_probability",
    )


def score_coordination(
    df: pd.DataFrame,
    lookback_seconds: int = 3600,
    min_wallets: int = 3,
    max_price: float = 0.20,
    fresh_threshold_trades: int = 5,
    tight_window_seconds: int = 1800,
    min_confidence: float = 0.4,
) -> pd.Series:
    """Score each trade by participation in coordinated entry patterns.

    Detects clusters of distinct wallets entering the same market+outcome
    within a time window, on minority-priced outcomes.

    Returns the confidence score for trades in detected clusters, 0 otherwise.
    """
    scores = pd.Series(0.0, index=df.index, name="score_coordination")

    # Only look at low-probability BUY trades
    candidates = df[(df["side"] == "BUY") & (df["price"] <= max_price)].copy()
    if candidates.empty:
        return scores

    # Wallet global trade counts for "freshness"
    wallet_trade_counts = df.groupby("proxy_wallet").size()

    # Group by market + outcome
    for (_cond_id, _outcome), group in candidates.groupby(
        ["condition_id", "outcome"],
    ):
        if len(group["proxy_wallet"].unique()) < min_wallets:
            continue

        # Sort by time and look for clusters within lookback window
        group = group.sort_values("timestamp")
        timestamps = group["timestamp"].values
        wallets = group["proxy_wallet"].values

        # Sliding window: for each trade, count distinct wallets within lookback
        for i in range(len(group)):
            t = timestamps[i]
            window_mask = (timestamps >= t - lookback_seconds) & (timestamps <= t)
            window_wallets = set(wallets[window_mask])

            if len(window_wallets) < min_wallets:
                continue

            # Compute confidence (same formula as CoordinatedEntryDetector)
            wallet_score = min((len(window_wallets) - 2) / 6.0, 1.0)

            fresh_count = sum(
                1 for w in window_wallets
                if wallet_trade_counts.get(w, 0) <= fresh_threshold_trades
            )
            freshness_score = fresh_count / len(window_wallets)

            window_times = timestamps[window_mask]
            time_spread = float(window_times.max() - window_times.min())
            tightness_score = (
                1.0 if time_spread <= 0
                else max(0.0, 1.0 - time_spread / tight_window_seconds)
            )

            avg_price = group.loc[
                group.index[window_mask], "price",
            ].mean()
            price_score = max(0.0, 1.0 - avg_price / max_price)

            confidence = (
                wallet_score + freshness_score + tightness_score + price_score
            ) / 4.0

            if confidence >= min_confidence:
                # Assign confidence to all trades in this window
                window_indices = group.index[window_mask]
                scores.loc[window_indices] = np.maximum(
                    scores.loc[window_indices], confidence,
                )

    return scores


def composite_score(
    df: pd.DataFrame,
    scores: dict[str, pd.Series],
    weights: dict[str, float] | None = None,
) -> pd.Series:
    """Compute weighted composite score from individual scorer outputs.

    Default weights match the whale detector's ScoringWeights.
    """
    if weights is None:
        weights = {
            "score_trade_size": 0.25,
            "score_timing": 0.15,
            "score_account_age": 0.15,
            "score_win_rate": 0.10,
            "score_probability": 0.15,
            "score_coordination": 0.20,
        }

    total_weight = sum(weights.values())
    weighted_sum = pd.Series(0.0, index=df.index)

    for name, weight in weights.items():
        if name in scores:
            weighted_sum += scores[name].reindex(df.index, fill_value=0.0) * weight

    return pd.Series(
        np.clip(weighted_sum / total_weight, 0, 1),
        index=df.index,
        name="composite_score",
    )
