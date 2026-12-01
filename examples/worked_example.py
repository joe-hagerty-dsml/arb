"""End-to-end demonstration of arb v0.2.

Runs on synthetic prices with ERCOT-like structure so it is reproducible
without network access. Swap in real ERCOT/CAISO prices and the workflow is
unchanged.

    python examples/worked_example.py
"""

from __future__ import annotations

import numpy as np

from arb import (
    ERCOT_PRODUCTS,
    AncillaryPrices,
    BatterySpec,
    DegradationModel,
    RollingIntrinsic,
    dispatch,
    perfect_forecaster,
    persistence_forecaster,
    rainflow_cycles,
    run_backtest,
    value_of_stochastic_solution,
)


def synthetic_prices(days: int = 90, seed: int = 7) -> np.ndarray:
    """Diurnal shape, noise, and a thin tail of scarcity spikes."""
    rng = np.random.default_rng(seed)
    hours = np.arange(days * 24)
    p = 35 + 28 * np.sin(2 * np.pi * (hours % 24) / 24 - 1.3)
    p = p + rng.normal(0, 6, hours.size)
    return p + (rng.random(hours.size) < 0.004) * rng.exponential(900, hours.size)


def main() -> None:
    rng = np.random.default_rng(7)
    spec = BatterySpec(power_mw=25, energy_mwh=100)  # 4-hour, 100 MWh
    prices = synthetic_prices()

    degr = DegradationModel(n_ref=5000, exponent=1.9, replacement_cost=12_000_000)
    cycle_cost = degr.marginal_cost_per_mwh(depth=0.8, energy_mwh=spec.energy_mwh)
    print(f"degradation marginal cost : ${cycle_cost:,.2f}/MWh discharged\n")

    print("Capture rate against perfect foresight")
    for label, fc in (
        ("perfect forecast", perfect_forecaster(prices)),
        ("persistence forecast", persistence_forecaster(prices)),
    ):
        policy = RollingIntrinsic(fc, lookahead_h=36, commit_h=1, cycle_cost=cycle_cost)
        print(f"  {label:22s}: {run_backtest(prices, spec, policy, cycle_cost=cycle_cost).summary()}")

    print("\nDay-ahead: energy only vs ancillary co-optimization")
    day = prices[:24]
    as_px = AncillaryPrices({p.name: rng.uniform(3, 14, 24) for p in ERCOT_PRODUCTS})
    energy_only = dispatch(day, spec, terminal_soc=0.5, cycle_cost=cycle_cost)
    co_opt = dispatch(
        day, spec, terminal_soc=0.5, cycle_cost=cycle_cost,
        products=ERCOT_PRODUCTS, as_prices=as_px,
    )
    print(f"  energy only  : ${energy_only.revenue:,.0f}")
    print(
        f"  co-optimized : ${co_opt.revenue:,.0f} "
        f"(energy ${co_opt.energy_revenue:,.0f} + AS ${co_opt.as_revenue:,.0f})"
    )

    print("\nValue of the stochastic solution")
    rt = day + rng.normal(0, 8, (30, 24))
    rt[:8, 19] += 1500  # scarcity in a quarter of futures
    v = value_of_stochastic_solution(day, rt, spec, soc0=0.5, terminal_soc=0.5)
    print(
        f"  stochastic ${v['stochastic']:,.0f} vs mean-price plan "
        f"${v['expected_value_solution']:,.0f} -> VSS ${v['vss']:,.0f}"
    )

    print("\nRealized degradation")
    soc = np.clip(np.cumsum(rng.normal(0, 0.05, 500)) + 0.5, 0.05, 0.95)
    cycles = rainflow_cycles(soc)
    print(f"  {len(cycles)} counted cycles -> {degr.fade(cycles) * 100:.4f}% capacity faded")


if __name__ == "__main__":
    main()
