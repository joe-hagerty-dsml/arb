"""Scenario intake.

``arb`` accepts either a raw array or a ``filt.ScenarioSet`` - the contract
``nodal`` and ``firm`` emit. Keeping the coercion in one place means the
solvers never care which forecaster produced their input, and the unit check
catches the class of bug where MW is handed to something expecting USD/MWh.
"""

from __future__ import annotations

import numpy as np

try:  # filt is a hard dependency, but keep the import defensive for partial installs
    from filt import ScenarioSet
except ImportError:  # pragma: no cover
    ScenarioSet = None  # type: ignore[assignment]

PRICE_UNITS = ("USD/MWh", "$/MWh", "usd/mwh")


def as_price_scenarios(obj, n_periods: int | None = None) -> np.ndarray:
    """Coerce a ``ScenarioSet`` or array to a ``(n_scenarios, n_periods)`` array.

    Raises if a ``ScenarioSet`` carries a non-price unit, which is the whole
    reason the contract records units at all.
    """
    if ScenarioSet is not None and isinstance(obj, ScenarioSet):
        if obj.unit not in PRICE_UNITS:
            raise ValueError(
                f"expected a price ScenarioSet (one of {PRICE_UNITS}), got unit {obj.unit!r}"
            )
        arr = np.asarray(obj.values, dtype=float)
    else:
        arr = np.atleast_2d(np.asarray(obj, dtype=float))

    if arr.ndim != 2:
        raise ValueError(f"scenarios must be 2-D, got shape {arr.shape}")
    if n_periods is not None and arr.shape[1] != n_periods:
        raise ValueError(f"scenarios span {arr.shape[1]} periods, expected {n_periods}")
    return arr


def reduce_scenarios(scenarios: np.ndarray, k: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Shrink an ensemble to ``k`` representatives with probabilities.

    Scenario reduction by k-means on the paths. A 500-member ensemble makes the
    deterministic-equivalent LP needlessly large; the tail matters, so the
    weights are kept rather than discarded.
    """
    s = np.asarray(scenarios, dtype=float)
    if k <= 0:
        raise ValueError("k must be positive")
    if k >= s.shape[0]:
        return s, np.full(s.shape[0], 1.0 / s.shape[0])

    rng = np.random.default_rng(seed)
    centers = s[rng.choice(s.shape[0], size=k, replace=False)].copy()
    assign = np.zeros(s.shape[0], dtype=int)
    for _ in range(25):
        d = ((s[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_assign = d.argmin(axis=1)
        if np.array_equal(new_assign, assign):
            break
        assign = new_assign
        for j in range(k):
            members = s[assign == j]
            if len(members):
                centers[j] = members.mean(axis=0)
    weights = np.array([(assign == j).sum() for j in range(k)], dtype=float)
    keep = weights > 0
    weights = weights[keep]
    return centers[keep], weights / weights.sum()
