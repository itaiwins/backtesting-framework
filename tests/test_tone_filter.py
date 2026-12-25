"""
Tests for the daily tone filter. No network: AssetFeed replies and price
candles are made up here.

Run with: python -m unittest discover -s tests
"""

import contextlib
import io
import unittest
from datetime import date, timedelta
from unittest import mock

import pandas as pd
import requests

from src import cli
from src.data import DataFetcher, OHLCVData
from src.strategies.base import Signal, Strategy
from src.strategies.tone_filter import ToneFilterStrategy
from src.tone import fetch_daily_tone

# Seven days that end the day before yesterday, like a late reply
LAST_DAY = date.today() - timedelta(days=2)
DAYS = [LAST_DAY - timedelta(days=i) for i in range(6, -1, -1)]
VALUES = [70, 30, 50, None, 80, 20, 60]
KEY = {"ASSETFEED_API_KEY": "test-key"}


def reply(data):
    response = mock.Mock()
    response.json.return_value = {"success": True, "data": data, "meta": None}
    return response


def fake_api(values=VALUES):
    coins = [
        {"id": 9, "symbol": "BTCX", "name": "Other"},
        {"id": 1, "symbol": "BTC", "name": "Bitcoin"},
    ]
    series = [{"date": d.isoformat(), "value": v} for d, v in zip(DAYS, values)]

    def get(url, params, headers, timeout):
        return reply(coins if url.endswith("search_cryptos") else {"series": series})

    return mock.patch("requests.get", side_effect=get)


def candles(closes):
    index = pd.DatetimeIndex([DAYS[0] + timedelta(days=i) for i in range(len(closes))])
    return pd.DataFrame(
        {c: closes for c in ("open", "high", "low", "close", "volume")},
        index=index,
        dtype=float,
    )


class Scripted(Strategy):
    def __init__(self, signals):
        super().__init__(name="Scripted")
        self.signals = signals

    def generate_signals(self, df):
        return pd.Series(self.signals, index=df.index)


class FetchToneTest(unittest.TestCase):
    def test_requests_seven_days_by_symbol_and_skips_null_days(self):
        with mock.patch.dict("os.environ", KEY), fake_api() as get:
            tone = fetch_daily_tone("BTCUSDT")

        search, chart = get.call_args_list
        self.assertEqual(search.kwargs["params"], {"query": "BTC"})
        self.assertEqual(
            chart.kwargs["params"],
            {"class": "crypto", "identifier": "BTC", "kind": "index", "days": 7},
        )
        self.assertEqual(chart.kwargs["headers"], {"Authorization": "Bearer test-key"})
        self.assertEqual(list(tone), [70, 30, 50, 80, 20, 60])
        self.assertNotIn(pd.Timestamp(DAYS[3]), tone.index)

    def test_missing_key(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "ASSETFEED_API_KEY"):
                fetch_daily_tone("BTC")

    def test_unknown_coin(self):
        with mock.patch.dict("os.environ", KEY), fake_api():
            with self.assertRaisesRegex(ValueError, "no coin"):
                fetch_daily_tone("NOPE")

    def test_all_days_null(self):
        with mock.patch.dict("os.environ", KEY), fake_api([None] * 7):
            with self.assertRaisesRegex(ValueError, "no tone readings"):
                fetch_daily_tone("BTC")

    def test_refused_requests_are_explained(self):
        # status and error code as the API sends them
        cases = [
            (401, "invalid_api_key", "rejected the API key"),
            (403, "tier_restricted", "does not include that many days, use 7 or fewer"),
            (429, "credits_exhausted", "no requests left for now"),
            (429, "insufficient_credits", "no requests left for now"),
            (429, "member_limit_reached", "no requests left for now"),
            (429, "rate_limited", "too many requests for now"),
            (500, "server_error", "HTTP 500"),
        ]
        for status, code, message in cases:
            refused = mock.Mock(status_code=status)
            refused.json.return_value = {"success": False, "error": {"code": code}}
            refused.raise_for_status.side_effect = requests.HTTPError(response=refused)
            with self.subTest(code=code), mock.patch.dict("os.environ", KEY), \
                    mock.patch("requests.get", return_value=refused):
                with self.assertRaisesRegex(ValueError, message):
                    fetch_daily_tone("BTC")

    def test_connection_failure(self):
        with mock.patch.dict("os.environ", KEY), \
                mock.patch("requests.get", side_effect=requests.ConnectionError("down")):
            with self.assertRaisesRegex(ValueError, "search_cryptos failed"):
                fetch_daily_tone("BTC")


class DaysOptionTest(unittest.TestCase):
    def test_tone_days_is_passed_to_the_api(self):
        argv = ["cli", "backtest", "-s", "tone", "-t", "BTC",
                "--start", DAYS[0].isoformat(), "--tone-days", "30"]
        with mock.patch.dict("os.environ", KEY), fake_api() as get, \
                mock.patch("sys.argv", argv):
            cli.create_strategy(cli.parse_args())

        self.assertEqual(get.call_args.kwargs["params"]["days"], 30)


class FilterTest(unittest.TestCase):
    def run_filter(self, signals, min_tone=50):
        readings = pd.Series(
            {pd.Timestamp(d): v for d, v in zip(DAYS, VALUES) if v is not None},
            dtype=float,
        )
        strategy = ToneFilterStrategy(Scripted(signals), readings, min_tone)
        with contextlib.redirect_stdout(io.StringIO()):
            return list(strategy.generate_signals(candles(range(len(signals)))))

    def test_buy_uses_the_previous_day(self):
        # Candle 0 has no day before it in the reply; candle 4 follows the
        # null day. Both are skipped, as are the days after 30 and 20.
        kept = self.run_filter([Signal.BUY] * 8)
        self.assertEqual(kept, [0, 1, 0, 1, 0, 1, 0, 1])

    def test_null_day_is_not_a_zero(self):
        kept = self.run_filter([Signal.BUY] * 8, min_tone=0)
        self.assertEqual(kept[4], Signal.HOLD)

    def test_sell_is_never_filtered(self):
        self.assertEqual(self.run_filter([Signal.SELL] * 8), [-1] * 8)


class CommandLineTest(unittest.TestCase):
    def test_backtest_with_seven_days(self):
        df = candles([10, 9, 8, 9, 11, 12, 9])
        ohlcv = OHLCVData("BTCUSDT", "1d", df.index[0], df.index[-1], df)
        argv = ["cli", "backtest", "-s", "tone", "-t", "BTC",
                "--start", DAYS[0].isoformat(), "--no-charts"]
        output = io.StringIO()

        with mock.patch.dict("os.environ", KEY), fake_api(), \
                mock.patch.object(DataFetcher, "fetch", return_value=ohlcv), \
                mock.patch("sys.argv", argv), contextlib.redirect_stdout(output):
            self.assertEqual(cli.main(), 0)

        self.assertIn("5 of 7 candles have a reading", output.getvalue())
        self.assertIn("SMA Crossover + Tone Filter", output.getvalue())


if __name__ == "__main__":
    unittest.main()
