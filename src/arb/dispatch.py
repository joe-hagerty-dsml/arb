"""Dispatch optimization.

v0.1 ships the perfect-foresight linear program, because it is the
denominator every honest storage result is reported against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from arb.battery import BatterySpec


@dataclass
class DispatchResult:
    charge_mw: np.ndarray
    discharge_mw: np.ndarray
    soc_mwh: np.ndarray
    revenue: float
    status: str

    @property
    def net_mw(self) -> np.ndarray:
        """Positive is injection to the grid."""
        return self.discharge_mw - self.charge_mw


def perfect_foresight(
    prices: np.ndarray,
    spec: BatterySpec,
    soc0: float = 0.5,
    terminal_soc: float | None = None,
    cycle_cost: float = 0.0,
) -> DispatchResult:
    """Maximize arbitrage revenue given known prices.

    Decision variables are hourly charge and discharge power. Efficiency is
    applied on both legs, so the round-trip loss is paid for, and an optional
    per-MWh ``cycle_cost`` charges discharge throughput for degradation.
    """
    p = np.asarray(prices, dtype=float)
    n = len(p)
    if n == 0:
        raise ValueError("prices must be non-empty")
    if not 0 <= soc0 <= 1:
        raise ValueError("soc0 is a fraction of capacity")

    # x = [charge_0..charge_{n-1}, discharge_0..discharge_{n-1}]
    c = np.concatenate([p, -(p - cycle_cost)])  # minimize negative profit

    tri = np.tril(np.ones((n, n)))
    A_soc = np.hstack([spec.eta_charge * tri, -tri / spec.eta_discharge])
    e0 = soc0 * spec.energy_mwh
    hi = spec.soc_max * spec.energy_mwh - e0
    lo = e0 - spec.soc_min * spec.energy_mwh
    A_ub = np.vstack([A_soc, -A_soc])
    b_ub = np.concatenate([np.full(n, hi), np.full(n, lo)])

    A_eq = b_eq = None
    if terminal_soc is not None:
        A_eq = A_soc[-1:, :]
        b_eq = np.array([terminal_soc * spec.energy_mwh - e0])

    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=[(0, spec.power_mw)] * (2 * n),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"dispatch LP failed: {res.message}")

    charge, discharge = res.x[:n], res.x[n:]
    soc = np.cumsum(spec.eta_charge * charge - discharge / spec.eta_discharge) + e0
    revenue = float(np.sum(p * (discharge - charge)) - cycle_cost * np.sum(discharge))
    return DispatchResult(charge, discharge, soc, revenue, res.message)


def stochastic_dispatch(scenarios, spec, **kw):  # pragma: no cover - v0.2
    raise NotImplementedError("two-stage stochastic program lands in v0.2; see docs/ROADMAP.md")
