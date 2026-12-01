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

**v0.1 scaffold.** Battery model, perfect-foresight LP, throughput degradation, and the capture-rate metric are implemented and tested. Stochastic dispatch and ancillary services are next.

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
