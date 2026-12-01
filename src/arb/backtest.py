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
from arb.policies import Policy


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
) -> BacktestResult:
    """Score a policy against perfect foresight on the same price history.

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

    blocks: list[float] = []
    net = result.net_mw
    e_cap = spec.energy_mwh
    for start in range(0, len(prices), block_size):
        stop = min(start + block_size, len(prices))
        sl = slice(start, stop)
        block_prices = prices[sl]
        if len(block_prices) < 2:
            continue

        realized_block = float(np.sum(block_prices * net[sl]))
        realized_block -= float(cycle_cost * result.discharge_mw[sl].sum())

        # Compare against an oracle facing the SAME inventory problem: it must
        # start where the policy started the block and finish where the policy
        # finished it. Without this, a block entered with a full battery beats
        # an oracle that starts at soc0 - and "capture rate" exceeds 100%.
        soc_in = soc0 if start == 0 else float(result.soc_mwh[start - 1] / e_cap)
        soc_out = float(result.soc_mwh[stop - 1] / e_cap)
        oracle_block = perfect_foresight(
            block_prices,
            spec,
            soc0=min(max(soc_in, spec.soc_min), spec.soc_max),
            terminal_soc=min(max(soc_out, spec.soc_min), spec.soc_max),
            cycle_cost=cycle_cost,
        ).revenue
        if oracle_block > 1e-9:
            blocks.append(realized_block / oracle_block)

    return BacktestResult(
        policy_revenue=result.revenue,
        perfect_revenue=oracle.revenue,
        capture_rate=capture_rate(result.revenue, oracle.revenue),
        block_capture=blocks,
        block_size=block_size,
    )
