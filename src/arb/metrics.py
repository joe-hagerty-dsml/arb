"""The metric the storage industry actually argues about."""

from __future__ import annotations


def capture_rate(realized_revenue: float, perfect_foresight_revenue: float) -> float:
    """Fraction of perfect-foresight revenue a strategy achieved.

    Reported per month and per ISO. A strategy scoring 0.85 in ERCOT is
    saying something precise; a strategy reporting raw dollars is not.
    """
    if perfect_foresight_revenue <= 0:
        raise ValueError("perfect-foresight revenue must be positive to normalize against")
    return float(realized_revenue / perfect_foresight_revenue)
