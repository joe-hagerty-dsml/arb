"""Parallel studies: the level where more cores actually help.

A single backtest is mostly sequential - a rolling policy carries state of
charge forward, so step ``t+1`` cannot start before step ``t`` finishes. Its
block oracles parallelise, but they are a few percent of the work, and
Amdahl's law caps the gain at a few percent too.

What does parallelise is the study around it: a parameter sweep, a fleet of
battery configurations, several ISOs, or a forecast-skill curve. Each run is
fully independent, so throughput scales with cores.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from arb.battery import BatterySpec
from arb.parallel import map_solves


@dataclass(frozen=True)
class StudyCase:
    """One independent run in a sweep."""

    label: str
    prices: np.ndarray
    spec: BatterySpec
    params: dict[str, Any]


def _run_case(job: tuple[StudyCase, Callable[[StudyCase], Any]]) -> tuple[str, Any]:
    case, fn = job
    return case.label, fn(case)


def run_sweep(
    cases: Sequence[StudyCase],
    runner: Callable[[StudyCase], Any],
    n_jobs: int | None = None,
) -> dict[str, Any]:
    """Run every case independently and collect results by label.

    ``runner`` must be a module-level function (picklable), taking a
    :class:`StudyCase` and returning whatever the study measures - a capture
    rate, a revenue, a full ``BacktestResult``.
    """
    labels = [c.label for c in cases]
    if len(set(labels)) != len(labels):
        raise ValueError("case labels must be unique")
    results = map_solves(_run_case, [(c, runner) for c in cases], n_jobs=n_jobs)
    return dict(results)
