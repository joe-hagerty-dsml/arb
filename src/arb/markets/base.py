"""What a market loader returns, and the cache that keeps it honest.

Every loader in this package returns a :class:`PriceSeries`: a timestamp
index, a value per interval, and enough provenance to say where it came
from. The shape is deliberately narrow, because the rest of ``arb`` should
not be able to tell ERCOT from CAISO, and a backtest that behaves
differently depending on which ISO filled the array is not measuring the
strategy.

Two conventions that are load-bearing:

**Timestamps are UTC and interval-beginning.** ISOs disagree about both.
CAISO publishes interval start and end in GMT alongside an operating hour
in Pacific prevailing time; ERCOT publishes local time with a separate
daylight-saving flag. Normalizing at the edge is the only place it can be
done once.

**A gap is a gap.** Missing intervals are not forward-filled and not
dropped. They are ``nan``, and :meth:`PriceSeries.coverage` reports how many
there are, because a backtest run over a series with a silent hole in it
will report a capture rate that no battery could have achieved.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CACHE_DIR = Path(os.environ.get("ARB_MARKET_CACHE", Path.home() / ".cache" / "arb" / "markets"))


@dataclass(frozen=True)
class PriceSeries:
    """Prices on a regular grid, with provenance.

    Parameters
    ----------
    timestamps:
        UTC, interval-beginning, strictly increasing.
    values:
        USD/MWh for energy, USD/MW-h for capacity products.
    interval_minutes:
        5 for real-time, 60 for day-ahead and most ancillary markets.
    iso, node, product, market:
        Where this came from. Carried so a figure or a results table can
        name its own source without the caller tracking it separately.
    """

    timestamps: np.ndarray
    values: np.ndarray
    interval_minutes: int
    iso: str
    node: str
    product: str = "energy"
    market: str = "DAM"
    units: str = "USD/MWh"
    source: str = ""

    def __post_init__(self) -> None:
        ts = np.asarray(self.timestamps, dtype="datetime64[s]")
        vals = np.asarray(self.values, dtype=float)
        if ts.shape != vals.shape:
            raise ValueError(f"timestamps and values must align: {ts.shape} vs {vals.shape}")
        if ts.size == 0:
            raise ValueError("an empty price series is a failed download, not a result")
        if ts.size > 1 and not np.all(np.diff(ts) > np.timedelta64(0, "s")):
            raise ValueError(
                "timestamps must be strictly increasing; duplicates usually mean a "
                "daylight-saving fall-back hour was concatenated rather than merged"
            )
        if self.interval_minutes <= 0:
            raise ValueError(f"interval_minutes must be positive, got {self.interval_minutes}")
        object.__setattr__(self, "timestamps", ts)
        object.__setattr__(self, "values", vals)

    def __len__(self) -> int:
        return int(self.timestamps.size)

    @property
    def hours(self) -> np.ndarray:
        """Duration of each interval in hours, for energy accounting."""
        return np.full(len(self), self.interval_minutes / 60.0)

    def coverage(self) -> dict[str, float]:
        """How complete this series is against its own grid.

        A backtest cannot tell the difference between a quiet market and a
        failed request, so the loader reports it instead.
        """
        expected = 1
        if len(self) > 1:
            span = (self.timestamps[-1] - self.timestamps[0]) / np.timedelta64(1, "m")
            expected = int(round(span / self.interval_minutes)) + 1
        present = int(np.isfinite(self.values).sum())
        return {
            "intervals": len(self),
            "expected": expected,
            "finite": present,
            "missing": expected - present,
            "coverage": round(present / expected, 4) if expected else 0.0,
        }

    def gaps(self) -> list[tuple[str, str]]:
        """Runs of missing intervals, as ISO timestamp pairs."""
        bad = ~np.isfinite(self.values)
        if not bad.any():
            return []
        edges = np.flatnonzero(np.diff(bad.astype(int)) != 0) + 1
        runs, start = [], 0 if bad[0] else None
        for e in edges:
            if bad[e]:
                start = e
            elif start is not None:
                runs.append((start, e - 1))
                start = None
        if start is not None:
            runs.append((start, len(bad) - 1))
        return [(str(self.timestamps[a]), str(self.timestamps[b])) for a, b in runs]

    def to_hourly(self) -> PriceSeries:
        """Average sub-hourly intervals up to the hour.

        Real-time prices are five-minute and a day-ahead schedule is hourly,
        so comparing them requires picking a side. Averaging is the right
        one for settlement: a battery holding a position through the hour is
        paid the mean of the intervals, not the first of them.
        """
        if self.interval_minutes >= 60:
            return self
        per_hour = 60 // self.interval_minutes
        n = (len(self) // per_hour) * per_hour
        if n == 0:
            raise ValueError("fewer than one whole hour of intervals")
        block = self.values[:n].reshape(-1, per_hour)
        # An hour with no finite interval in it stays missing rather than
        # becoming a nan-mean warning and an implicit zero.
        empty = np.all(~np.isfinite(block), axis=1)
        hourly = np.full(block.shape[0], np.nan)
        if (~empty).any():
            hourly[~empty] = np.nanmean(block[~empty], axis=1)
        return PriceSeries(
            timestamps=self.timestamps[:n:per_hour],
            values=hourly,
            interval_minutes=60,
            iso=self.iso,
            node=self.node,
            product=self.product,
            market=self.market,
            units=self.units,
            source=f"{self.source} (averaged to hourly)",
        )

    def describe(self) -> str:
        c = self.coverage()
        finite = self.values[np.isfinite(self.values)]
        lo = f"{finite.min():,.2f}" if finite.size else "n/a"
        hi = f"{finite.max():,.2f}" if finite.size else "n/a"
        return (
            f"{self.iso} {self.market} {self.product} at {self.node}\n"
            f"  {len(self):,} intervals of {self.interval_minutes} min, "
            f"{self.timestamps[0]} to {self.timestamps[-1]}\n"
            f"  {lo} to {hi} {self.units}, coverage {100 * c['coverage']:.1f}% "
            f"({c['missing']} missing)"
        )


@dataclass
class Cache:
    """On-disk cache keyed by the request, not by the response.

    ISO endpoints are slow, rate limited, and occasionally down. Caching by
    a hash of the query means a rerun of a study is free and reproducible,
    and means a transient failure halfway through a year-long pull does not
    cost the part that already succeeded.
    """

    root: Path = field(default_factory=lambda: CACHE_DIR)

    def path(self, key: dict) -> Path:
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
        iso = str(key.get("iso", "unknown")).lower()
        return self.root / iso / f"{digest}.json"

    def get(self, key: dict):
        p = self.path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            p.unlink(missing_ok=True)  # a truncated write is not a cache hit
            return None

    def put(self, key: dict, payload) -> None:
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(p)  # atomic, so an interrupted run cannot poison the cache
