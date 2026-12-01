# arb

**Degradation-aware BESS dispatch, scored the way the industry actually argues about it: percent of perfect-foresight revenue captured.**

Storage revenue claims are only meaningful against a denominator. `arb` implements
the perfect-foresight linear program first, so that every later strategy -
stochastic, rolling-intrinsic, or reinforcement learning - reports a **capture rate**
against the same upper bound, on the same prices, under the same efficiency and
degradation assumptions.

Round-trip losses are charged on both legs, state-of-charge violations raise rather
than clip, and cycling costs enter the objective.

## Status

**v0.2.** Stochastic two-settlement dispatch, non-anticipative physical dispatch, ancillary co-optimization with energy-sufficiency limits, ASTM rainflow degradation, deterministic and ensemble rolling policies, scenario reduction, and a capture-rate backtest harness - 46 tests, all green. Live ERCOT/CAISO loaders are next.

## Install

```bash
git clone https://github.com/joe-hagerty-dsml/arb.git
cd arb
pip install -e ".[dev]"
```

## Quickstart

```python
import numpy as np
from arb import BatterySpec, capture_rate, perfect_foresight

spec = BatterySpec(power_mw=25, energy_mwh=100)      # 4-hour battery
prices = np.tile([15.0] * 6 + [120.0] * 6, 30)       # 30 days, hourly
upper_bound = perfect_foresight(prices, spec, cycle_cost=15.0)

print(f"{upper_bound.revenue:,.0f} USD")
print(capture_rate(upper_bound.revenue * 0.84, upper_bound.revenue))  # 0.84
```

## What it produces

`python examples/worked_example.py` on 90 days of synthetic ERCOT-like prices,
a 25 MW / 100 MWh battery, and a $12M replacement cost:

```
degradation marginal cost : $19.63/MWh discharged

Capture rate against perfect foresight
  perfect forecast      : capture 100.0% (521,713 of 521,713 USD)
  persistence forecast  : capture  28.7% (149,958 of 521,713 USD)
                          by block: 42.8%, 53.3%, 6.8%

Day-ahead: energy only vs ancillary co-optimization
  energy only  : $3,035
  co-optimized : $12,949  (energy $2,149 + AS $11,520)

Value of the stochastic solution
  stochastic $26,278 vs mean-price plan $5,619  ->  VSS $20,659
```

And `python examples/forecast_value.py`, sweeping forecast skill through the
same battery and the same backtest:

```
forecast                          CRPS     capture       revenue
----------------------------------------------------------------
perfect (upper bound)             0.00     100.0%       257,023
ensemble sigma=2.0                0.51     100.0%       256,982
ensemble sigma=10.0               2.55      99.1%       254,752
ensemble sigma=20.0               5.10      95.8%       246,162
ensemble sigma=40.0              10.20      86.4%       221,983
persistence (point)                         41.9%       107,661
```

Capture rate falls monotonically with CRPS, which is the point: forecasting
work has a dollar value, and this is how you measure it. Note the gap between
the point forecast (41.9%) and an ensemble of comparable central skill - most
of the loss is not knowing the *distribution*, not missing the mean.

Three further findings, all reproducible above:

1. **Forecast error is most of the gap.** An oracle captures 100%; persistence
   captures 29%. The block breakdown shows where it is lost - 6.8% in the block
   containing the scarcity spikes, because a persistence forecast cannot see them.
2. **Ancillary revenue dominates energy arbitrage** for a 4-hour battery at these
   prices, which is why the energy-sufficiency constraint matters so much.
3. **Adapting to uncertainty is worth real money** when the price distribution is
   skewed: planning on the mean leaves most of the scarcity value unharvested.

## Scale and parallelism

Two changes make multi-year studies practical:

**Sparse formulation.** State of charge is an explicit variable per period tied
by a one-row balance equality, rather than a cumulative sum of charge and
discharge. The cumulative form produces a dense lower-triangular block with
`O(n^2)` entries - a two-year hourly oracle needed ~19.6 GB and was killed by
the OOM reaper. The balance form is `O(n)` non-zeros with SOC limits as plain
variable bounds:

| two-year hourly backtest | before | after |
|---|---|---|
| peak RSS | ~19.6 GB (OOM) | **0.19 GB** |
| completes | no | yes, 40 s |

**Parallelism where it actually helps.** A single rolling backtest is mostly
sequential - the policy carries state of charge forward, so step `t+1` waits
on step `t`. Its block oracles do parallelise, but they are ~4% of the work,
and measuring it confirmed Amdahl's law: `n_jobs` 1 -> 14 moved a two-year
backtest from 39.5 s to 39.9 s, i.e. nothing.

The level that scales is the study around it - a fleet sweep, a parameter
grid, several ISOs:

```python
from arb.studies import StudyCase, run_sweep
results = run_sweep(cases, my_runner, n_jobs=12)
```

| 12 independent 60-day backtests | time |
|---|---|
| `n_jobs=1` | 39.4 s |
| `n_jobs=4` | 10.6 s |
| `n_jobs=12` | **5.7 s (6.9x)** |

Array-level acceleration comes from `filt.backend` (torch/JAX/CuPy/Dask), but
it does not help here: the cost is HiGHS, a single-threaded C++ simplex.
Being clear about which axis a workload lives on is the point.

## Design

Price and generation scenarios arrive as `ScenarioSet`s from `nodal` and `firm`; the optimizer never knows where they came from. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md). Next: two-stage stochastic program, ERCOT ancillary co-optimization, full rainflow fade, RL baseline.

## Suite

Part of a four-repo stack: [`filt`](https://github.com/joe-hagerty-dsml/filt) (methods core) ->
[`nodal`](https://github.com/joe-hagerty-dsml/nodal) (price forecasting) /
[`firm`](https://github.com/joe-hagerty-dsml/firm) (generation forecasting) ->
[`arb`](https://github.com/joe-hagerty-dsml/arb) (storage dispatch).

## License

MIT - see [LICENSE](LICENSE).
