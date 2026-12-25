"""
Daily tone data from AssetFeed.

AssetFeed publishes a sentiment index for an asset once a day, from
0 (very bearish) to 100 (very bullish). This module fetches that series
so a strategy can use it next to the price candles.

API reference: https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=backtesting-framework
The key is read from the ASSETFEED_API_KEY environment variable.
"""

import os
from typing import Optional

import pandas as pd
import requests

API_URL = "https://api.assetfeed.com/api/v2"
# The windows the API accepts. What a key may ask for depends on the key.
DAY_CHOICES = [3, 7, 14, 30, 90, 180, 365]


def _refusal(response) -> str:
    """What happened, and what to do, for a request the API refused."""
    try:
        code = response.json()["error"]["code"]
    except (AttributeError, KeyError, TypeError, ValueError):
        code = None
    status = getattr(response, "status_code", None)
    if status == 401:
        return "AssetFeed rejected the API key. Check ASSETFEED_API_KEY."
    if code == "tier_restricted":
        return "AssetFeed: this key does not include that many days, use 7 or fewer (--tone-days)."
    if code in ("credits_exhausted", "insufficient_credits", "member_limit_reached"):
        return "AssetFeed: this key has no requests left for now."
    if status == 429:
        return "AssetFeed: too many requests for now. Try again later."
    return f"AssetFeed request failed (HTTP {status})."


def _get(endpoint: str, params: dict, api_key: str, timeout: int):
    """Call one AssetFeed endpoint and return the "data" part of the reply."""
    try:
        response = requests.get(
            f"{API_URL}/{endpoint}",
            params=params,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()["data"]
    except requests.HTTPError as e:
        raise ValueError(_refusal(e.response)) from e
    except (requests.RequestException, KeyError, TypeError, ValueError) as e:
        raise ValueError(f"AssetFeed request {endpoint} failed: {e}") from e


def fetch_daily_tone(
    ticker: str,
    days: int = 7,
    api_key: Optional[str] = None,
    timeout: int = 30,
) -> pd.Series:
    """
    Fetch the daily tone of a coin.

    Args:
        ticker: Ticker as used by the backtester (e.g. "BTC" or "BTCUSDT").
        days: Days of history to request.
        api_key: AssetFeed key (defaults to ASSETFEED_API_KEY).
        timeout: Request timeout in seconds.

    Returns:
        Series of index values by date. Days with too few posts to tell
        are left out; they are not zeros.

    Raises:
        ValueError: If the key is missing, the coin is unknown, a request
            fails, or there are no readings.
    """
    api_key = api_key or os.environ.get("ASSETFEED_API_KEY")
    if not api_key:
        raise ValueError("Set ASSETFEED_API_KEY to use the tone filter")

    symbol = ticker.upper()
    for quote in ("USDT", "USDC", "BUSD"):
        if symbol.endswith(quote) and len(symbol) > len(quote):
            symbol = symbol[: -len(quote)]
            break

    # The search also matches similar coins, so keep only an exact symbol.
    coins = _get("search_cryptos", {"query": symbol}, api_key, timeout)
    coin = next(
        (c["symbol"] for c in coins if c.get("symbol", "").upper() == symbol),
        None,
    )
    if coin is None:
        raise ValueError(f"AssetFeed has no coin with the symbol {symbol}")

    data = _get(
        "get_chart_data",
        {"class": "crypto", "identifier": coin, "kind": "index", "days": days},
        api_key,
        timeout,
    )
    readings = {
        pd.Timestamp(point["date"]): point["value"]
        for point in data["series"]
        if point["value"] is not None
    }
    if not readings:
        raise ValueError(f"AssetFeed has no tone readings for {symbol}")

    return pd.Series(readings, dtype=float).sort_index()
