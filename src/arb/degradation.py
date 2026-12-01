"""Cycle counting and degradation cost.

Revenue studies that ignore degradation overstate value and recommend
dispatch no asset manager would sign off on.
"""

from __future__ import annotations

import numpy as np


def equivalent_full_cycles(discharge_mwh: np.ndarray, energy_mwh: float) -> float:
    """Throughput-based EFC - the simple, auditable measure."""
    if energy_mwh <= 0:
        raise ValueError("energy_mwh must be positive")
    return float(np.sum(np.maximum(np.asarray(discharge_mwh, dtype=float), 0.0)) / energy_mwh)


def throughput_cost(discharge_mwh: np.ndarray, energy_mwh: float, cost_per_cycle: float) -> float:
    """Degradation cost charged per equivalent full cycle."""
    if cost_per_cycle < 0:
        raise ValueError("cost_per_cycle must be non-negative")
    return equivalent_full_cycles(discharge_mwh, energy_mwh) * cost_per_cycle


def rainflow_half_cycles(soc: np.ndarray) -> list[float]:
    """Depth of each half cycle in a state-of-charge path.

    A reversal-based simplification: full rainflow with residue pairing lands
    in v0.2, where it feeds a depth-dependent (non-linear) fade model.
    """
    s = np.asarray(soc, dtype=float)
    if s.size < 3:
        return []
    d = np.diff(s)
    turns = [0] + [i + 1 for i in range(len(d) - 1) if d[i] * d[i + 1] < 0] + [len(s) - 1]
    return [abs(s[b] - s[a]) for a, b in zip(turns[:-1], turns[1:], strict=False)]
