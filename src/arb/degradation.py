"""Cycle counting and degradation cost.

Revenue studies that ignore degradation overstate value and recommend dispatch
no asset manager would sign off on. Two levels are provided: a throughput
proxy (simple, auditable) and rainflow counting with a depth-dependent fade
model (what a real warranty argument uses).
"""

from __future__ import annotations

from dataclasses import dataclass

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


def turning_points(x: np.ndarray) -> np.ndarray:
    """Reduce a series to its reversals, keeping the first and last points."""
    s = np.asarray(x, dtype=float)
    if s.size < 3:
        return s.copy()
    d = np.diff(s)
    nz = d != 0
    if not nz.any():
        return np.array([s[0], s[-1]])
    keep = [0]
    prev = np.sign(d[nz][0])
    for i in range(1, len(d)):
        if d[i] == 0:
            continue
        sgn = np.sign(d[i])
        if sgn != prev:
            keep.append(i)
            prev = sgn
    keep.append(len(s) - 1)
    return s[np.array(keep)]


@dataclass(frozen=True)
class Cycle:
    """One counted cycle: ``depth`` is range as a fraction of capacity."""

    depth: float
    mean: float
    count: float  # 1.0 for a full cycle, 0.5 for a residue half-cycle


def rainflow_cycles(soc: np.ndarray) -> list[Cycle]:
    """ASTM E1049 four-point rainflow counting.

    Operates on fractional state of charge and returns full cycles plus the
    half-cycles left in the residue. Depth matters because lithium fade is
    strongly non-linear in depth of discharge - ten 10% cycles do far less
    damage than one 100% cycle.
    """
    pts = list(turning_points(soc))
    cycles: list[Cycle] = []
    stack: list[float] = []
    for p in pts:
        stack.append(p)
        while len(stack) >= 4:
            r1 = abs(stack[-3] - stack[-4])
            r2 = abs(stack[-2] - stack[-3])
            r3 = abs(stack[-1] - stack[-2])
            if r2 <= r1 and r2 <= r3:
                cycles.append(
                    Cycle(depth=r2, mean=(stack[-2] + stack[-3]) / 2.0, count=1.0)
                )
                del stack[-3:-1]
            else:
                break
    for a, b in zip(stack[:-1], stack[1:], strict=False):
        if a != b:
            cycles.append(Cycle(depth=abs(b - a), mean=(a + b) / 2.0, count=0.5))
    return cycles


@dataclass
class DegradationModel:
    """Depth-dependent capacity fade.

    Cycle life follows ``N(d) = n_ref * (d / d_ref) ** -exponent``, the usual
    power-law fit to manufacturer DoD curves. End of life is reached at
    ``eol_fade`` (commonly 20% capacity loss), and the marginal cost of a cycle
    is the fraction of life it consumes times the replacement cost.
    """

    n_ref: float = 5000.0          # cycles at the reference depth
    d_ref: float = 1.0             # reference depth of discharge (fraction)
    exponent: float = 1.9          # >1 means shallow cycling is disproportionately cheap
    eol_fade: float = 0.20         # capacity loss defining end of life
    replacement_cost: float = 0.0  # $ to replace the pack

    def __post_init__(self) -> None:
        if self.n_ref <= 0 or not 0 < self.d_ref <= 1:
            raise ValueError("n_ref must be positive and d_ref in (0, 1]")
        if self.exponent <= 0 or not 0 < self.eol_fade <= 1:
            raise ValueError("exponent must be positive and eol_fade in (0, 1]")
        if self.replacement_cost < 0:
            raise ValueError("replacement_cost must be non-negative")

    def cycles_to_failure(self, depth: float) -> float:
        if not 0 < depth <= 1:
            raise ValueError("depth must lie in (0, 1]")
        return float(self.n_ref * (depth / self.d_ref) ** -self.exponent)

    def fade(self, cycles: list[Cycle]) -> float:
        """Fractional capacity lost by a list of counted cycles."""
        total = 0.0
        for c in cycles:
            if c.depth <= 0:
                continue
            total += c.count * self.eol_fade / self.cycles_to_failure(c.depth)
        return float(total)

    def cost(self, cycles: list[Cycle]) -> float:
        """Dollar cost of the life consumed."""
        return float(self.fade(cycles) / self.eol_fade * self.replacement_cost)

    def marginal_cost_per_mwh(self, depth: float, energy_mwh: float) -> float:
        """Degradation cost per MWh discharged at a given cycle depth.

        This is the number to pass as ``cycle_cost`` to the dispatch LP, which
        is linear and so needs a single marginal rate rather than a curve.
        """
        if energy_mwh <= 0:
            raise ValueError("energy_mwh must be positive")
        life_fraction = 1.0 / self.cycles_to_failure(depth)
        return float(life_fraction * self.replacement_cost / (depth * energy_mwh))


def rainflow_half_cycles(soc: np.ndarray) -> list[float]:
    """Depths of every counted cycle - thin wrapper kept for v0.1 callers."""
    return [c.depth for c in rainflow_cycles(soc)]
