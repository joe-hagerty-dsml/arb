"""Physical battery model.

Deliberately explicit about efficiency and state of charge: the two places
storage revenue studies most often quietly cheat.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BatterySpec:
    """A grid-scale battery.

    Parameters
    ----------
    power_mw:
        Maximum charge and discharge power.
    energy_mwh:
        Usable energy capacity.
    eta_charge, eta_discharge:
        One-way efficiencies; round-trip is their product.
    soc_min, soc_max:
        Fractional state-of-charge limits.
    """

    power_mw: float
    energy_mwh: float
    eta_charge: float = 0.92
    eta_discharge: float = 0.92
    soc_min: float = 0.05
    soc_max: float = 0.95

    def __post_init__(self) -> None:
        if self.power_mw <= 0 or self.energy_mwh <= 0:
            raise ValueError("power and energy must be positive")
        if not 0 < self.eta_charge <= 1 or not 0 < self.eta_discharge <= 1:
            raise ValueError("efficiencies must lie in (0, 1]")
        if not 0 <= self.soc_min < self.soc_max <= 1:
            raise ValueError("require 0 <= soc_min < soc_max <= 1")

    @property
    def round_trip(self) -> float:
        return self.eta_charge * self.eta_discharge

    @property
    def duration_h(self) -> float:
        return self.energy_mwh / self.power_mw


def simulate_soc(
    spec: BatterySpec, charge_mw: np.ndarray, discharge_mw: np.ndarray, soc0: float
) -> np.ndarray:
    """Walk state of charge forward in MWh; raises if limits are violated."""
    c = np.asarray(charge_mw, dtype=float)
    d = np.asarray(discharge_mw, dtype=float)
    soc = soc0 * spec.energy_mwh
    path = np.empty(len(c))
    lo, hi = spec.soc_min * spec.energy_mwh, spec.soc_max * spec.energy_mwh
    for t in range(len(c)):
        soc += spec.eta_charge * c[t] - d[t] / spec.eta_discharge
        if soc < lo - 1e-6 or soc > hi + 1e-6:
            raise ValueError(f"state of charge left its limits at period {t}: {soc:.3f} MWh")
        path[t] = soc
    return path
