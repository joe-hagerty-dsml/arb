# User guide

Every public API in `arb`, with worked examples and the failure modes worth
knowing. Formulations are in [theory.md](theory.md).

---

## 1. `BatterySpec` — the asset

```python
from arb import BatterySpec

spec = BatterySpec(
    power_mw=25.0,        # inverter rating
    energy_mwh=100.0,     # usable capacity
    eta_charge=0.92,      # one-way efficiencies
    eta_discharge=0.92,
    soc_min=0.05,         # fractional limits
    soc_max=0.95,
)

spec.round_trip    # 0.846
spec.duration_h    # 4.0
```

Validated at construction: non-positive power or energy, efficiencies outside
$(0,1]$, or $\underline{s} \ge \overline{s}$ all raise. Use
`simulate_soc(spec, charge, discharge, soc0)` to walk a schedule forward — it
**raises** on a limit violation rather than clipping, because a clipped
schedule silently becomes a different schedule.

---

## 2. Solvers

Three, differing only in what they know when they decide.

| Function | Information | Use for |
|---|---|---|
| `perfect_foresight` | all prices known | the benchmark denominator |
| `dispatch` | prices known, AS co-optimized | day-ahead planning, AS studies |
| `stochastic_dispatch` | DA known, RT uncertain | two-settlement bidding |
| `two_stage_physical` | scenarios, commit window fixed | inside rolling policies |

### 2.1 `perfect_foresight` and `dispatch`

```python
from arb import dispatch, perfect_foresight

res = perfect_foresight(prices, spec, soc0=0.5, terminal_soc=0.5, cycle_cost=15.0)

res.charge_mw, res.discharge_mw    # (n,) schedules
res.soc_mwh                        # (n,) state of charge
res.net_mw                         # discharge - charge, positive = injecting
res.revenue                        # energy + AS - degradation
res.energy_revenue, res.as_revenue, res.degradation_cost
res.throughput_mwh
```

`perfect_foresight` is `dispatch` without ancillary products — one function,
two names, because the benchmark role deserves to be explicit at call sites.

### 2.2 `stochastic_dispatch`

```python
from arb import stochastic_dispatch, value_of_stochastic_solution

res = stochastic_dispatch(da_prices, rt_scenarios, spec, terminal_soc=0.5)
res.da_charge_mw, res.da_discharge_mw    # the here-and-now decision
res.rt_charge_mw                          # (S, n) recourse per scenario
res.expected_revenue, res.scenario_revenue

vss = value_of_stochastic_solution(da_prices, rt_scenarios, spec)
print(vss["vss"])    # >= 0 always; near zero means uncertainty does not matter here
```

`rt_scenarios` accepts a `filt.ScenarioSet` (as `nodal` emits) or a raw
`(S, n)` array. A `ScenarioSet` carrying a non-price unit is **rejected** —
the dimensional mistake this catches is passing MW where USD/MWh is expected.

### 2.3 `two_stage_physical`

Use this, not `stochastic_dispatch`, when the first stage is physical
operation rather than a financial position:

```python
from arb import two_stage_physical

plan = two_stage_physical(scenarios, spec, commit_h=4, soc0=0.5)
plan.commit_charge_mw     # identical across scenarios by construction
```

Non-anticipativity is imposed as equality constraints over the commit window.
See [theory.md §5.2](theory.md#52-non-anticipativity-and-why-a-rolling-policy-needs-a-different-program)
for why the two-settlement program silently fails in this role.

---

## 3. Ancillary services

```python
from arb import ERCOT_PRODUCTS, AncillaryPrices, AncillaryProduct, dispatch

custom = (
    AncillaryProduct("regup", direction="up", duration_h=1.0, deploy_fraction=0.15),
    AncillaryProduct("ecrs",  direction="up", duration_h=2.0, deploy_fraction=0.05),
)
prices_as = AncillaryPrices({"regup": np.full(24, 8.0), "ecrs": np.full(24, 11.0)})

res = dispatch(prices, spec, products=custom, as_prices=prices_as)
res.awards["regup"]     # (n,) MW committed
```

| Field | Meaning |
|---|---|
| `direction` | `"up"` needs injection capability, `"down"` absorption |
| `duration_h` | hours the award must be sustainable — the energy constraint |
| `deploy_fraction` | expected energy actually deployed per MW awarded |

Products not present in `AncillaryPrices` price at zero rather than raising,
so a market subset is expressible without constructing dummy series.

---

## 4. Degradation

```python
from arb import DegradationModel, rainflow_cycles
from arb.degradation import equivalent_full_cycles, throughput_cost

degr = DegradationModel(
    n_ref=5000,                  # cycles at the reference depth
    d_ref=1.0,                   # reference depth of discharge
    exponent=1.9,                # >1: shallow cycling disproportionately cheap
    eol_fade=0.20,               # capacity loss defining end of life
    replacement_cost=12_000_000,
)

lam = degr.marginal_cost_per_mwh(depth=0.8, energy_mwh=100.0)   # for the LP
cycles = rainflow_cycles(soc_fraction_path)                      # for accounting
degr.fade(cycles)      # fractional capacity lost
degr.cost(cycles)      # dollars of life consumed
```

`equivalent_full_cycles` and `throughput_cost` provide the simpler
throughput-based view when an auditable number matters more than depth
sensitivity.

---

## 5. Policies

A policy sees forecasts, not the future, and carries state of charge forward.

```python
from arb import RollingIntrinsic, StochasticRolling
from arb.policies import ensemble_forecaster, perfect_forecaster, persistence_forecaster

RollingIntrinsic(perfect_forecaster(prices), lookahead_h=36, commit_h=1)
RollingIntrinsic(persistence_forecaster(prices, season=24), 36, 1)
StochasticRolling(ensemble_forecaster(prices, sigma=10.0), 24, commit_h=4, max_scenarios=8)
```

| Parameter | Effect |
|---|---|
| `lookahead_h` | optimization window; too short truncates the arbitrage opportunity |
| `commit_h` | hours executed before re-optimizing; 1 is most adaptive, larger is cheaper |
| `cycle_cost` | degradation rate passed through to the LP |
| `max_scenarios` | ensembles reduced to this many representatives (`StochasticRolling`) |

A custom forecaster is any callable `(start_index, horizon) -> array`. For
`StochasticRolling` it returns a `ScenarioSet` or an `(S, horizon)` array.
**Settlement always uses realized prices**, never the forecast.

---

## 6. Backtesting

```python
from arb import run_backtest

bt = run_backtest(prices, spec, policy, soc0=0.5, cycle_cost=15.0,
                  block_size=24 * 30, n_jobs=1)

bt.capture_rate      # fraction of the perfect-foresight bound
bt.block_capture     # per-block (monthly by default)
bt.summary()
```

Block capture rates use an **inventory-matched** oracle — same entering and
exiting SOC as the policy — so carried charge cannot inflate a month past
100%. `n_jobs` spreads block oracles across processes, but see §8.

---

## 7. Parameter and fleet studies

```python
from arb.studies import StudyCase, run_sweep

cases = [
    StudyCase(label=f"{p}MW_{e}MWh", prices=prices, spec=BatterySpec(p, e), params={})
    for p, e in [(25, 50), (25, 100), (25, 200), (50, 200)]
]

def capture(case):                       # module-level: must be picklable
    policy = RollingIntrinsic(perfect_forecaster(case.prices), 36, 1)
    return run_backtest(case.prices, case.spec, policy).capture_rate

results = run_sweep(cases, capture, n_jobs=12)
```

---

## 8. Where parallelism helps, and where it does not

A single rolling backtest is **mostly sequential** — the policy carries SOC
forward, so step $t+1$ waits on step $t$. Its block oracles parallelize, but
they are about 4% of the work:

| two-year backtest | time |
|---|---|
| `n_jobs=1` | 39.5 s |
| `n_jobs=14` | 39.9 s |

Amdahl's law, exactly as predicted. The level that scales is the study:

| 12 independent 60-day backtests | time |
|---|---|
| `n_jobs=1` | 39.4 s |
| `n_jobs=12` | **5.7 s (6.9×)** |

Array backends (`filt.backend`) do not help here either: the cost is HiGHS, a
single-threaded C++ simplex. Knowing which axis a workload lives on is the
whole point.

---

## Common pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Revenue in a flat market | Inventory liquidation | Pass `terminal_soc=soc0` |
| Capture rate above 100% in a block | Oracle not inventory-matched | Use `run_backtest`, which does this |
| AS revenue implausibly high | Energy sufficiency omitted | Set `duration_h` per product |
| Policy ignores its forecast | Two-settlement used for physical commitment | Use `two_stage_physical` |
| `MemoryError` on a long horizon | Pre-0.2 dense formulation | Upgrade; SOC is now a sparse variable |
| Parallel no faster | Sequential policy dominates | Parallelize the study, not the backtest |
