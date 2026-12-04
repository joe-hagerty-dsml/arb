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
> optimizer will sell whatever energy it started with, which is free revenue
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

# what the realized schedule actually cost
cycles = rainflow_cycles(result.soc_mwh / spec.energy_mwh)
print(f"{len(cycles)} cycles, {degr.fade(cycles) * 100:.4f}% capacity faded")
```

Optimize with the linear rate, account with the exact count.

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
| Verify behavior yourself | [User acceptance tests](uat.md) |
| See what is planned | [Roadmap](ROADMAP.md) |

## A note on honesty

Three behaviors in this library exist specifically to stop storage revenue
being overstated, because each is a common way published numbers go wrong:

1. Efficiency is charged on **both** legs of every cycle.
2. `simulate_soc` **raises** on a limit violation rather than clipping.
3. Block capture rates compare against an **inventory-matched** oracle, so a
   month entered with a full battery cannot exceed 100%.

If a result here looks worse than one you have seen elsewhere, one of these is
usually why.

---

## Risk, in one more call

Expected revenue is the wrong objective for a single asset with a covenant.
Sweep risk aversion and read the curve:

```python
from arb.risk import risk_frontier

for point in risk_frontier(scenarios, spec, commit_h=24, alpha=0.9):
    print(f"lambda {point.risk_aversion:4.2f}  E[R] {point.expected_revenue:9,.0f}  "
          f"CVaR90 {point.cvar:9,.0f}  given up {point.mean_given_up:7,.0f}")
```

```
lambda 0.00  E[R]    11,047  CVaR90     6,153  given up       0
lambda 0.20  E[R]    10,980  CVaR90     6,570  given up      67
lambda 0.40  E[R]    10,934  CVaR90     6,683  given up     114
lambda 0.75  E[R]    10,880  CVaR90     6,714  given up     168
lambda 1.00  E[R]     8,233  CVaR90     7,260  given up   2,815
```

The first \$530 of tail protection costs \$114 of expected revenue. The next
\$546 costs \$2,647. Where the curve is flat, take the protection; where it
turns, that is a judgment call rather than an optimization.

`commit_h` is what makes this meaningful - it is how much of the schedule is
locked in before the uncertainty resolves. With hourly recourse there is
almost nothing to hedge and the frontier is correctly flat.

---

## A co-located project

```python
from arb.colocated import colocated_dispatch, generation_only_revenue

base, spilled = generation_only_revenue(prices, generation_mw, poi_mw=100.0)
print(f"the plant alone earns {base:,.0f} USD and spills {spilled:,.0f} MWh")

result = colocated_dispatch(
    prices, generation_mw, spec,
    poi_mw=100.0,                # over-built: nameplate is 150 MW
    grid_charge_fraction=0.25,   # investment tax credit threshold
    cycle_cost=10.0,             # throughput is not free; see the user guide
)
print(result.summary())
```

```
revenue 948,606 USD against 806,685 generation-only (+17.6%); curtailed 0 MWh,
recovered 1,976 MWh of spill, grid charging 25.0%
```

The number a developer cares about is the uplift over the plant they would
have built anyway - and most of it, on an over-built project, comes from
recovering energy the interconnection could never have passed.
