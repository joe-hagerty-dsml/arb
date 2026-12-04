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

## 9. Risk-aware dispatch

Everything above maximizes expected revenue. A merchant asset with a covenant
does not.

```python
from arb.risk import cvar_dispatch, risk_frontier

result = cvar_dispatch(
    scenarios, spec, commit_h=24,      # the whole day committed, as a DA bid
    alpha=0.95,                        # the worst 5% of outcomes
    risk_aversion=0.5,                 # 0 = risk-neutral, 1 = maximize the tail
)
print(result.summary())
```

```
E[R] 10,914  CVaR90 6,700  VaR 11,496  shortfall 4,214  (lambda = 0.50)
```

| Attribute | Meaning |
|---|---|
| `expected_revenue` | the mean, as every other solver reports |
| `cvar` | mean revenue in the worst `1 - alpha` of scenarios |
| `value_at_risk` | the quantile the tail begins at - the optimizing $\zeta$ |
| `tail_shortfall` | how far the tail mean sits below the mean; report both |
| `commit_charge_mw` | the here-and-now schedule, identical across scenarios |

### 9.1 Pick lambda from the curve, not from taste

```python
for point in risk_frontier(scenarios, spec, commit_h=24, alpha=0.9):
    print(f"{point.risk_aversion:.2f}  E[R] {point.expected_revenue:,.0f}  "
          f"CVaR {point.cvar:,.0f}  given up {point.mean_given_up:,.0f}")
```

Read the shape. Where the frontier is flat, tail protection is nearly free and
declining it is leaving an option on the table; where it turns, protection is
being paid for out of the mean and the decision is a judgment call. On the
documented fixture the first \$530 of tail costs \$114 and the next \$546
costs \$2,647.

### 9.2 Risk aversion only matters for what is locked in

**`commit_h` is the parameter that makes this meaningful.** With `commit_h=1`
every period after the first adapts to the realized scenario, so the schedule
carries one hour of exposure and the frontier is correctly almost flat. Set it
to the window you are actually committing - a day-ahead bid, a contracted
schedule - or the result will look like risk aversion does nothing.

### 9.3 Ancillary awards inside the stochastic program

```python
result = cvar_dispatch(
    scenarios, spec, commit_h=1,
    products=ERCOT_PRODUCTS, as_prices=as_prices,
)
```

Awards are non-anticipative over the **whole horizon** by default, because
capacity is sold in a day-ahead auction and cannot be re-bid once real-time
prices are known. `as_commit_h` shortens that window; doing so lets the model
re-bid with hindsight and the resulting ancillary revenue is not obtainable.

---

## 10. Co-located generation and storage

```python
from arb.colocated import colocated_dispatch, generation_only_revenue

result = colocated_dispatch(
    prices, generation_mw, spec,
    poi_mw=100.0,                  # interconnection limit, below nameplate
    grid_charge_fraction=0.25,     # the investment tax credit threshold
    cycle_cost=10.0,               # see the warning below
)
print(result.summary())
```

```
revenue 948,606 USD against 806,685 generation-only (+17.6%); curtailed 0 MWh,
recovered 1,976 MWh of spill, grid charging 25.0%
```

The number that matters to a developer is `uplift_pct` - what the storage adds
over the plant they would have built anyway - not the co-located revenue.

| Attribute | Meaning |
|---|---|
| `uplift`, `uplift_pct` | against the generation-only counterfactual |
| `recovered_mwh` | spill the interconnection could not have passed, stored instead |
| `grid_charge_share` | the figure a tax-equity partner checks, each year |
| `export_mw` | net flow at the POI; negative is import |

### 10.1 Always pass a cycle cost when the grid-charging limit binds

The limit is a *ratio*, so a model with no cost of throughput can relax it by
cycling energy pointlessly to grow the denominator - charging from the plant
and discharging in the same hour purely to earn the right to charge more from
the grid later. The schedule is optimal for the problem as stated and is not
operable.

A `RuntimeWarning` names the magnitude when it happens:

```
2,680 MWh was charged and discharged in the same period. With a binding
grid-charging limit (25%) and cycle_cost=0, the model can relax the limit by
inflating total charging volume ...
```

The fix is a realistic `cycle_cost`. The threshold is not a constant - it is
wherever a wasted round trip costs more than the grid charging it unlocks - so
the warning reports what was measured rather than asserting a safe default.

### 10.2 Sizing the interconnection

```python
base, spilled = generation_only_revenue(prices, generation_mw, poi_mw=100.0)
```

Run it first. If `spilled` is zero the project is not over-built, the battery
has no spill to recover, and its uplift will be pure arbitrage - a materially
smaller number, and one a standalone model would have given you.

---

## 11. Metrics

```python
from arb.metrics import RevenueStack, capture_rate, equivalent_full_cycles, tb_spread
```

| Call | Answers | Caveat |
|---|---|---|
| `capture_rate` | how good is this *strategy*? | the denominator must be inventory-matched |
| `tb_spread` | how good is this *market*? | an upper bound; not a capture-rate denominator |
| `equivalent_full_cycles` | is it inside warranty? | the unit every warranty is written in |
| `realized_round_trip` | did the window close cleanly? | a deviation from nameplate is a signal about the window |
| `RevenueStack` | what is the investment case? | quoted per MW-year, against a per-kW capital cost |

`tb_spread(prices, 4, round_trip=spec.round_trip)` gives the
efficiency-adjusted version. The correction scales with the *charging price*,
not with the spread, so a market whose bottom hours are near zero is barely
affected.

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
| Risk aversion changes nothing | `commit_h=1`, so nothing is locked in | Commit the window you actually bid |
| `cvar_dispatch` at `lambda=1` gives up a lot of mean | The tail objective is indifferent among safe schedules | Expected - the tie is broken toward the mean, but the mean is no longer in the objective |
| Charge and discharge in the same hour | Ratio constraint with free throughput | Pass a realistic `cycle_cost`; the warning names the magnitude |
| Co-located uplift smaller than expected | Project is not over-built, so there is no spill to recover | Check `generation_only_revenue(...)[1]` first |
| TB4 much higher than realized margin | It is an upper bound under perfect foresight | Use `capture_rate` to compare strategies |
