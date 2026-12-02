# Getting started

From install to a capture-rate backtest in ten minutes.

## Install

```bash
pip install git+https://github.com/joe-hagerty-dsml/arb.git
```

Development:

```bash
git clone https://github.com/joe-hagerty-dsml/arb.git
cd arb
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Requires Python 3.11+, NumPy, SciPy (for the HiGHS solver) and
[`filt`](https://github.com/joe-hagerty-dsml/filt), which supplies the
`ScenarioSet` contract that `nodal` and `firm` emit.

## Your first dispatch

```python
import numpy as np
from arb import BatterySpec, perfect_foresight

spec = BatterySpec(power_mw=25, energy_mwh=100)      # a 4-hour battery
prices = np.tile([15.0] * 6 + [120.0] * 6, 30)       # 30 days, hourly

result = perfect_foresight(prices, spec, cycle_cost=15.0)

print(f"revenue      ${result.revenue:,.0f}")
print(f"throughput    {result.throughput_mwh:,.0f} MWh")
print(f"SOC range     {result.soc_mwh.min():.1f} - {result.soc_mwh.max():.1f} MWh")
```

This is the **upper bound**: what the asset would have earned knowing every
price in advance. It is not a forecast of revenue — it is the denominator
every real strategy is measured against.

> **Pass `terminal_soc=0.5` if you want arbitrage alone.** Without it the
> optimiser will sell whatever energy it started with, which is free revenue
> that has nothing to do with skill. See
> [theory.md §2.2](theory.md#22-the-terminal-constraint-matters).

## Measuring a strategy

```python
from arb import RollingIntrinsic, run_backtest
from arb.policies import persistence_forecaster

policy = RollingIntrinsic(
    persistence_forecaster(prices),   # yesterday's shape as a forecast
    lookahead_h=36,
    commit_h=1,
    cycle_cost=15.0,
)
bt = run_backtest(prices, spec, policy, cycle_cost=15.0)
print(bt.summary())
# capture 41.9% (107,661 of 257,023 USD); by block: 42.8%, 53.3%, 6.8%
```

**Capture rate** is the fraction of perfect-foresight revenue the policy
achieved on identical prices and physics. It is the number the storage
industry actually argues about, because it removes price level, volatility and
asset size from the comparison.

## Pricing degradation properly

```python
from arb import DegradationModel, rainflow_cycles

degr = DegradationModel(n_ref=5000, exponent=1.9, replacement_cost=12_000_000)

# the single marginal rate the LP can carry
cycle_cost = degr.marginal_cost_per_mwh(depth=0.8, energy_mwh=spec.energy_mwh)
print(f"${cycle_cost:.2f}/MWh discharged")

# what the realised schedule actually cost
cycles = rainflow_cycles(result.soc_mwh / spec.energy_mwh)
print(f"{len(cycles)} cycles, {degr.fade(cycles) * 100:.4f}% capacity faded")
```

Optimise with the linear rate, account with the exact count.

## Adding ancillary services

```python
from arb import ERCOT_PRODUCTS, AncillaryPrices, dispatch

as_prices = AncillaryPrices({"regup": np.full(24, 8.0), "ecrs": np.full(24, 11.0)})
res = dispatch(
    prices[:24], spec,
    terminal_soc=0.5,
    products=ERCOT_PRODUCTS,
    as_prices=as_prices,
)
print(f"energy ${res.energy_revenue:,.0f} + AS ${res.as_revenue:,.0f}")
```

Awards are limited by inverter headroom **and** by whether the battery holds
enough energy to sustain the award for the product's full duration. A 1-hour
battery cannot sell 4-hour Non-Spin at rated power, and `arb` enforces that.

## Run the examples

```bash
python examples/worked_example.py     # degradation, AS, VSS, rainflow
python examples/forecast_value.py     # forecast skill -> capture rate -> dollars
jupyter lab examples/notebooks/
```

## Where to go next

| If you want to… | Read |
|---|---|
| Use the full API | [User guide](user-guide.md) |
| Check the formulations | [Mathematical reference](theory.md) |
| Understand the design | [Architecture](ARCHITECTURE.md) |
| Verify behaviour yourself | [User acceptance tests](uat.md) |
| See what is planned | [Roadmap](ROADMAP.md) |

## A note on honesty

Three behaviours in this library exist specifically to stop storage revenue
being overstated, because each is a common way published numbers go wrong:

1. Efficiency is charged on **both** legs of every cycle.
2. `simulate_soc` **raises** on a limit violation rather than clipping.
3. Block capture rates compare against an **inventory-matched** oracle, so a
   month entered with a full battery cannot exceed 100%.

If a result here looks worse than one you have seen elsewhere, one of these is
usually why.
