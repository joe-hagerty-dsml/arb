"""Operating policies.

A policy is what you can actually run: it sees forecasts, not the future, and
carries state of charge from one decision to the next. Policies are scored
against ``perfect_foresight`` on identical prices and identical physics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from arb.battery import BatterySpec
from arb.dispatch import dispatch

Forecaster = Callable[[int, int], np.ndarray]
"""``(start_index, horizon) -> price forecast of length horizon``."""


class Policy(Protocol):
    def run(self, realized_prices: np.ndarray, spec: BatterySpec) -> "PolicyResult": ...


@dataclass
class PolicyResult:
    charge_mw: np.ndarray
    discharge_mw: np.ndarray
    soc_mwh: np.ndarray
    revenue: float
    n_reoptimizations: int

    @property
    def net_mw(self) -> np.ndarray:
        return self.discharge_mw - self.charge_mw


def perfect_forecaster(prices: np.ndarray) -> Forecaster:
    """Oracle forecaster - used to isolate horizon truncation from forecast error."""
    p = np.asarray(prices, dtype=float)

    def f(start: int, horizon: int) -> np.ndarray:
        return p[start : start + horizon]

    return f


def persistence_forecaster(prices: np.ndarray, season: int = 24) -> Forecaster:
    """Yesterday's shape, repeated - the baseline a real desk must beat."""
    p = np.asarray(prices, dtype=float)

    def f(start: int, horizon: int) -> np.ndarray:
        if start < season:
            return np.full(horizon, p[:start].mean() if start else p[0])
        base = p[start - season : start]
        reps = int(np.ceil(horizon / season))
        return np.tile(base, reps)[:horizon]

    return f


@dataclass
class RollingIntrinsic:
    """Re-optimize over a rolling look-ahead window, commit only the near term.

    This is the workhorse policy for merchant storage: solve the deterministic
    problem on the current forecast, execute the next ``commit_h`` hours, slide
    forward, and repeat with the state of charge you actually ended up in.

    Parameters
    ----------
    lookahead_h:
        Length of the optimization window.
    commit_h:
        Hours executed before re-optimizing.
    cycle_cost:
        Degradation charge per MWh discharged, passed through to the LP.
    """

    forecaster: Forecaster
    lookahead_h: int = 24
    commit_h: int = 1
    soc0: float = 0.5
    cycle_cost: float = 0.0

    def __post_init__(self) -> None:
        if self.lookahead_h <= 0 or self.commit_h <= 0:
            raise ValueError("lookahead_h and commit_h must be positive")
        if self.commit_h > self.lookahead_h:
            raise ValueError("commit_h cannot exceed lookahead_h")

    def run(self, realized_prices: np.ndarray, spec: BatterySpec) -> PolicyResult:
        realized = np.asarray(realized_prices, dtype=float)
        n = len(realized)
        if n == 0:
            raise ValueError("realized_prices must be non-empty")

        charge = np.zeros(n)
        discharge = np.zeros(n)
        soc_path = np.zeros(n)
        soc_frac = self.soc0
        revenue = 0.0
        reopts = 0

        t = 0
        while t < n:
            horizon = min(self.lookahead_h, n - t)
            forecast = np.asarray(self.forecaster(t, horizon), dtype=float)
            if len(forecast) != horizon:
                raise ValueError(f"forecaster returned {len(forecast)} values, expected {horizon}")
            plan = dispatch(forecast, spec, soc0=soc_frac, cycle_cost=self.cycle_cost)
            reopts += 1

            commit = min(self.commit_h, horizon)
            c = plan.charge_mw[:commit]
            d = plan.discharge_mw[:commit]
            charge[t : t + commit] = c
            discharge[t : t + commit] = d

            # settle at realized prices, not at the prices we hoped for
            revenue += float(np.sum(realized[t : t + commit] * (d - c)))
            revenue -= float(self.cycle_cost * d.sum())

            e = soc_frac * spec.energy_mwh
            for i in range(commit):
                e += spec.eta_charge * c[i] - d[i] / spec.eta_discharge
                soc_path[t + i] = e
            soc_frac = float(np.clip(e / spec.energy_mwh, spec.soc_min, spec.soc_max))
            t += commit

        return PolicyResult(charge, discharge, soc_path, revenue, reopts)
