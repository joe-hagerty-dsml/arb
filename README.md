# arb

**Degradation-aware battery dispatch, scored the way the industry argues about
it: percent of perfect-foresight revenue captured.**

[![ci](https://github.com/joe-hagerty-dsml/arb/actions/workflows/ci.yml/badge.svg)](https://github.com/joe-hagerty-dsml/arb/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![code style](https://img.shields.io/badge/style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

Storage revenue claims are only meaningful against a denominator. `arb`
implements the perfect-foresight linear program first, so every later strategy
— stochastic, rolling-intrinsic, or reinforcement learning — reports a
**capture rate** against the same upper bound, on the same prices, under the
same efficiency and degradation assumptions.

## Install

```bash
pip install git+https://github.com/joe-hagerty-dsml/arb.git
```

## Quickstart

```python
import numpy as np
from arb import BatterySpec, capture_rate, perfect_foresight

spec = BatterySpec(power_mw=25, energy_mwh=100)      # 4-hour battery
prices = np.tile([15.0] * 6 + [120.0] * 6, 30)       # 30 days, hourly

bound = perfect_foresight(prices, spec, terminal_soc=0.5, cycle_cost=15.0)
print(f"${bound.revenue:,.0f}")
print(capture_rate(bound.revenue * 0.84, bound.revenue))   # 0.84
```

## What a better forecast is worth

30 days, 25 MW / 100 MWh, identical physics and degradation
(`examples/forecast_value.py`):

| forecast | CRPS | capture | revenue |
|---|---|---|---|
| perfect (upper bound) | 0.00 | 100.0% | $257,023 |
| ensemble σ=10 | 2.55 | 99.1% | $254,752 |
| ensemble σ=40 | 10.20 | 86.4% | $221,983 |
| persistence (point) | — | 41.9% | $107,661 |

Capture rate falls monotonically with forecast error. The gap between a point
forecast and an ensemble of comparable central accuracy is the value of
knowing the *distribution*.

## Six behaviors that exist to prevent overstated revenue

1. **Efficiency is charged on both legs** of every cycle, so round-trip loss
   cannot be skipped.
2. **Ancillary awards are limited by energy sufficiency, not just headroom** —
   a 1-hour battery cannot deliver four-hour reserve at rated power.
3. **Block capture rates compare against an inventory-matched oracle**, so a
   month entered with a full battery cannot exceed 100%.
4. **Ancillary awards inside the stochastic program are non-anticipative** over
   the auction window — capacity is sold day-ahead and cannot be re-bid once
   real-time prices are known.
5. **Charging and discharging share one inverter**, so their sum is bounded by
   its rating rather than each being bounded separately.
6. **A schedule that cycles energy to no purpose is warned about**, with the
   megawatt-hours named, instead of being returned in silence.

If a result here looks worse than one you have seen elsewhere, one of these is
usually why. See [docs/theory.md](docs/theory.md).

## Risk: the mean is not the objective

Expected revenue is the right objective for an infinitely diversified owner.
A single merchant asset with a debt service covenant needs the tail.
`cvar_dispatch` maximizes a convex combination of the mean and the conditional
value at risk through the Rockafellar–Uryasev linear form, and `risk_frontier`
sweeps the trade:

| λ | E[R] | CVaR₉₀ | mean given up | tail gained |
|---|---|---|---|---|
| 0.00 | 11,047 | 6,153 | 0 | 0 |
| 0.40 | 10,934 | 6,683 | 114 | 530 |
| 0.75 | 10,880 | 6,714 | 168 | 561 |
| 1.00 | 8,233 | 7,260 | 2,815 | 1,108 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/risk-frontier-dark.svg">
  <img alt="Mean-CVaR efficient frontier. Expected revenue falls gently as CVaR rises from 6,150 to about 6,700 dollars, then drops steeply toward the maximum-CVaR point at 7,260." src="docs/figures/risk-frontier-light.svg">
</picture>

The first $530 of tail protection costs $114 of expected revenue — close
enough to free that declining it is leaving an option on the table. The next
$546 costs $2,647. Where the curve is flat, take it; where it turns, that is a
judgment call rather than an optimization.

`risk_aversion=0` reproduces the risk-neutral program exactly, which the test
suite asserts rather than assumes.

## Co-located generation and storage

A battery behind the same interconnection as a solar plant is not a standalone
battery. Most co-located projects are over-built relative to their point of
interconnection, so the battery's first job is recovering energy that would
otherwise be clipped away at zero marginal cost — and the investment tax
credit caps how much it may charge from the grid.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/colocated-uplift-dark.svg">
  <img alt="Grouped bars of revenue uplift over the plant alone, at six interconnection ratios, under three grid-charging rules. Uplift falls as the interconnection widens, and the gap between unrestricted and no grid charging widens with it." src="docs/figures/colocated-uplift-light.svg">
</picture>

| POI as % of nameplate | spill, MWh | grid charging free | 25% cap | none |
|---|---|---|---|---|
| 50% | 5,816 | +30.5% | +28.8% | +23.5% |
| 70% | 1,766 | +22.8% | +16.9% | +11.6% |
| 100% | 0 | +19.2% | +11.3% | +6.1% |

Uplift rises as the interconnection tightens, and the tax-credit constraint
costs *more* where the spill is smaller — the credit is cheapest to keep
exactly where the project is most over-built.

## Three limits the documentation states rather than hides

**TB4 is not an achievable margin.** The industry benchmark overstates what a
four-hour battery takes by a quarter to a third — with perfect foresight. A
real policy takes less again.

**Risk aversion only matters for what is locked in.** With hourly recourse the
schedule carries one hour of exposure and the mean–CVaR frontier is correctly
flat. If it moved a great deal under full recourse, non-anticipativity would
not be being imposed.

**A ratio constraint can be gamed, and will be.** The grid-charging limit is a
share of total charging energy, so a model with free throughput relaxes it by
cycling energy to no purpose. The library adds a single-inverter constraint
and warns, naming the megawatt-hours, rather than returning the inflated
number in silence.

## Documentation

| Document | Covers |
|---|---|
| [Getting started](docs/getting-started.md) | Install, first dispatch, capture rate |
| [User guide](docs/user-guide.md) | Batteries, solvers, policies, backtests |
| [Mathematical reference](docs/theory.md) | Every formulation in full |
| [Architecture](docs/ARCHITECTURE.md) | Module boundaries and design rationale |
| [Acceptance tests](docs/uat.md) | Scenarios traced to automated tests |
| [Development lifecycle](docs/sdlc.md) | Branching, verification, release policy |
| [Roadmap](docs/ROADMAP.md) | What is planned and in what order |
| [Contributing](CONTRIBUTING.md) | Development setup and the three gates |
| [Changelog](CHANGELOG.md) | Version history |

Runnable notebooks:

1. [Dispatch and capture rate](examples/notebooks/01_dispatch_and_capture.ipynb) — the upper bound, policies, what a forecast is worth
2. [Risk and co-location](examples/notebooks/02_risk_and_colocation.ipynb) — the mean-CVaR frontier, and a battery behind a solar plant's interconnection

## The suite

Four libraries that compose, plus two that feed them:

```
        filt ──────────────┬──────────────┐
   (numerics, backends)    │              │
                        nodal           firm
                   (price scenarios) (generation scenarios)
                           └──────┬───────┘
                                  ▼
                                 arb
                        (storage dispatch)

        hzrd ─────────────▶ rsk
   (hazard indices)    (asset & portfolio risk)
```

| Repository | Role |
|---|---|
| [`filt`](https://github.com/joe-hagerty-dsml/filt) | state-space filtering, scoring rules, tail estimation, array backends |
| [`nodal`](https://github.com/joe-hagerty-dsml/nodal) | multi-ISO price forecasting and benchmark harness |
| [`firm`](https://github.com/joe-hagerty-dsml/firm) | coherent probabilistic renewable generation forecasting |
| [`arb`](https://github.com/joe-hagerty-dsml/arb) | degradation-aware battery dispatch and capture-rate backtests |
| [`hzrd`](https://github.com/joe-hagerty-dsml/hzrd) | physics-first spatio-temporal hazard modeling |
| [`rsk`](https://github.com/joe-hagerty-dsml/rsk) | actuarial risk, capital and allocation for energy assets |
| [`plat`](https://github.com/joe-hagerty-dsml/plat) | GPU-rendered maps for H3-keyed and point geospatial data |

## License

MIT — see [LICENSE](LICENSE).
