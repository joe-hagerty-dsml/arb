"""Backtesting: run a policy over a price history and report capture rate.

Capture rate is the only number in this repo that should be quoted without
context, because it is already normalized: the same battery, the same prices,
the same degradation assumption, divided by the best any strategy could have
done knowing the future.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arb.battery import BatterySpec
from arb.dispatch import perfect_foresight
from arb.metrics import capture_rate
from arb.parallel import map_solves
from arb.policies import Policy


def _solve_block(job: tuple) -> float:
    """One block oracle. Module-level and picklable so it can run in a pool."""
    prices, spec, soc_in, soc_out, cycle_cost = job
    return perfect_foresight(
        prices, spec, soc0=soc_in, terminal_soc=soc_out, cycle_cost=cycle_cost
    ).revenue


@dataclass
class BacktestResult:
    policy_revenue: float
    perfect_revenue: float
    capture_rate: float
    block_capture: list[float]
    block_size: int

    def summary(self) -> str:
        blocks = ", ".join(f"{c:.1%}" for c in self.block_capture)
        return (
            f"capture {self.capture_rate:.1%} "
            f"({self.policy_revenue:,.0f} of {self.perfect_revenue:,.0f} USD); "
            f"by block: {blocks}"
        )


def run_backtest(
    realized_prices: np.ndarray,
    spec: BatterySpec,
    policy: Policy,
    soc0: float = 0.5,
    cycle_cost: float = 0.0,
    block_size: int = 24 * 30,
    n_jobs: int | None = 1,
) -> BacktestResult:
    """Score a policy against perfect foresight on the same price history.

    ``n_jobs`` spreads the per-block oracle solves across processes; the
    default of 1 keeps test runs and notebooks single-process. Pass ``None``
    to use every core but two.

    ``block_size`` controls the reporting granularity (default: monthly for
    hourly prices). Block capture rates matter because storage revenue is
    violently seasonal - an annual average hides the months that paid for the
    asset.
    """
    prices = np.asarray(realized_prices, dtype=float)
    if len(prices) == 0:
        raise ValueError("realized_prices must be non-empty")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    result = policy.run(prices, spec)
    oracle = perfect_foresight(prices, spec, soc0=soc0, cycle_cost=cycle_cost)

    net = result.net_mw
    e_cap = spec.energy_mwh

    # Each block oracle is an independent LP, so they are solved in parallel.
    # Compare against an oracle facing the SAME inventory problem: it must
    # start where the policy started the block and finish where the policy
    # finished it. Without this, a block entered with a full battery beats an
    # oracle that starts at soc0 - and "capture rate" exceeds 100%.
    jobs, realized = [], []
    for start in range(0, len(prices), block_size):
        stop = min(start + block_size, len(prices))
        sl = slice(start, stop)
        block_prices = prices[sl]
        if len(block_prices) < 2:
            continue
        rev = float(np.sum(block_prices * net[sl]))
        rev -= float(cycle_cost * result.discharge_mw[sl].sum())
        realized.append(rev)
        soc_in = soc0 if start == 0 else float(result.soc_mwh[start - 1] / e_cap)
        soc_out = float(result.soc_mwh[stop - 1] / e_cap)
        clamp = lambda v: min(max(v, spec.soc_min), spec.soc_max)  # noqa: E731
        jobs.append((block_prices, spec, clamp(soc_in), clamp(soc_out), cycle_cost))

    oracle_blocks = map_solves(_solve_block, jobs, n_jobs=n_jobs)
    blocks = [r / o for r, o in zip(realized, oracle_blocks, strict=True) if o > 1e-9]

    return BacktestResult(
        policy_revenue=result.revenue,
        perfect_revenue=oracle.revenue,
        capture_rate=capture_rate(result.revenue, oracle.revenue),
        block_capture=blocks,
        block_size=block_size,
    )
