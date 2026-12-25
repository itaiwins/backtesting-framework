"""
Daily Tone Filter Strategy.

Wraps another strategy and only lets its BUY signals through when the
previous day's tone was high enough. SELL signals are never filtered.
"""

from typing import Any

import pandas as pd

from .base import Signal, Strategy


class ToneFilterStrategy(Strategy):
    """
    Entry filter based on a daily tone series.

    A BUY from the base strategy on a given candle is kept only if the
    tone of the day before is at least min_tone. The previous day is used
    because a day's value is not complete until that day is over. If there
    is no reading for that day, the BUY is skipped.

    Attributes:
        base: Strategy that produces the signals.
        tone: Tone values (0-100) indexed by date.
        min_tone: Lowest tone that allows an entry.

    Example:
        >>> from src.tone import fetch_daily_tone
        >>> strategy = ToneFilterStrategy(
        ...     SMACrossoverStrategy(2, 3), fetch_daily_tone("BTC")
        ... )
    """

    def __init__(self, base: Strategy, tone: pd.Series, min_tone: float = 50):
        super().__init__(name=f"{base.name} + Tone Filter")
        self.base = base
        self.tone = tone
        self.min_tone = min_tone

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Generate base signals and drop the BUYs the tone does not support.

        Args:
            df: DataFrame with OHLCV data indexed by candle open time.

        Returns:
            Series of Signal values.
        """
        signals = self.base.generate_signals(df).copy()

        previous_day = df.index.normalize() - pd.Timedelta(days=1)
        tone = pd.Series(self.tone.reindex(previous_day).to_numpy(), index=df.index)

        buys = signals == Signal.BUY
        allowed = tone >= self.min_tone  # False where there is no reading
        signals[buys & ~allowed] = Signal.HOLD

        print(
            f"Tone filter: {tone.notna().sum()} of {len(df)} candles have a reading, "
            f"{(buys & allowed).sum()} of {buys.sum()} buy signals kept"
        )

        return signals

    def get_params(self) -> dict[str, Any]:
        """Return strategy parameters."""
        return {"min_tone": self.min_tone, "base": str(self.base)}
