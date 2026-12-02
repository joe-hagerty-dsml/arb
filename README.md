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

## Three behaviours that exist to prevent overstated revenue

1. **Efficiency is charged on both legs** of every cycle, so round-trip loss
   cannot be skipped.
2. **Ancillary awards are limited by energy sufficiency, not just headroom** —
   a 1-hour battery cannot deliver four-hour reserve at rated power.
3. **Block capture rates compare against an inventory-matched oracle**, so a
   month entered with a full battery cannot exceed 100%.

If a result here looks worse than one you have seen elsewhere, one of these is
usually why. See [docs/theory.md](docs/theory.md).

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

Runnable: [`01_dispatch_and_capture.ipynb`](examples/notebooks/01_dispatch_and_capture.ipynb)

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
| [`hzrd`](https://github.com/joe-hagerty-dsml/hzrd) | physics-first spatio-temporal hazard modelling |
| [`rsk`](https://github.com/joe-hagerty-dsml/rsk) | actuarial risk, capital and allocation for energy assets |

## License

MIT — see [LICENSE](LICENSE).
