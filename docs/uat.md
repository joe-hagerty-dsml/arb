# User acceptance testing

UAT here means: *can a competent user, reading only the documentation, reach
the documented outcome?* Each scenario below states the goal, the steps, and
the observable acceptance criterion. Every one is backed by an automated test
so the document cannot quietly go stale.

## How to run the acceptance suite

```bash
pip install -e ".[dev]"
pytest -q                    # 119 tests
```

Scenario coverage is traced to tests in the table's final column.

## Scenarios

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-01 | Specify a battery | `BatterySpec(power_mw, energy_mwh, ...)` | Rejects impossible efficiencies and SOC limits | `tests/test_battery.py` |
| UAT-02 | Compute the revenue upper bound | `perfect_foresight(prices, spec)` | Buys low, sells high, never violates power or energy limits | `tests/test_dispatch.py` |
| UAT-03 | Price degradation into dispatch | `cycle_cost=` from `DegradationModel` | Higher cycle cost strictly reduces throughput | `tests/test_dispatch.py` |
| UAT-04 | Co-optimize ancillary services | `products=ERCOT_PRODUCTS` | Awards respect headroom and energy sufficiency | `tests/test_ancillary.py` |
| UAT-05 | Hedge against price uncertainty | `stochastic_dispatch(da, scenarios, spec)` | Value of the stochastic solution is non-negative | `tests/test_stochastic.py` |
| UAT-06 | Run an operable policy | `RollingIntrinsic(...).run(prices, spec)` | Settles at realized prices; respects all physical limits | `tests/test_policies.py` |
| UAT-07 | Measure forecast value | Backtest with ensembles of varying skill | Capture rate increases monotonically with forecast skill | `tests/test_policies.py` |
| UAT-08 | Sweep a fleet in parallel | `run_sweep(cases, runner, n_jobs=12)` | Results identical to serial execution | `tests/test_studies.py` |

### Risk

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-09 | Recover the risk-neutral program | `cvar_dispatch(..., risk_aversion=0.0)` | Expected revenue equals `two_stage_physical` to solver tolerance | `test_risk.py::test_risk_neutral_reproduces_the_existing_stochastic_solver` |
| UAT-10 | Measure the tail honestly | `cvar_dispatch(...).cvar` | Equals the CVaR of the scenario revenues the schedule produced | `test_reported_cvar_matches_the_realized_scenario_distribution` |
| UAT-11 | Trade mean for tail | `risk_frontier(...)` | CVaR rises and expected revenue falls monotonically with risk aversion | `test_risk_aversion_buys_tail_protection_with_expected_revenue` |
| UAT-12 | Know when risk aversion is irrelevant | `risk_frontier(..., commit_h=1)` | The frontier is flat when nothing is locked in | `test_full_recourse_leaves_almost_nothing_to_hedge` |
| UAT-13 | Keep decisions non-anticipative | Inspect the committed window | Identical across every scenario | `test_committed_decisions_are_identical_across_scenarios` |
| UAT-14 | Sell reserve honestly under uncertainty | `cvar_dispatch(products=..., as_prices=...)` | Awards are fixed across scenarios and respect energy sufficiency | `test_ancillary_awards_*` |

### Co-located generation and storage

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-15 | Respect the interconnection | `colocated_dispatch(..., poi_mw=...)` | Net export never exceeds the limit in either direction | `test_colocated.py::test_export_never_exceeds_the_interconnection_limit` |
| UAT-16 | Recover clipped energy | Over-built plant | More than half the generation-only spill is stored instead | `test_storage_recovers_energy_the_interconnection_could_not_pass` |
| UAT-17 | Respect the tax-credit limit | `grid_charge_fraction=0.25` | Grid charging stays below the cap, and the cap costs measurable revenue | `test_grid_charging_share_is_capped`, `test_the_tax_credit_constraint_costs_real_money` |
| UAT-18 | Refuse an inoperable schedule silently | Binding ratio with `cycle_cost=0` | A `RuntimeWarning` names the megawatt-hours cycled to no purpose | `test_a_binding_ratio_with_free_throughput_is_warned_about` |
| UAT-19 | One inverter, not two | Any solution | Charge plus discharge never exceeds the power rating | `test_one_inverter_bounds_charging_and_discharging_together` |
| UAT-20 | Close the accounting | Any solution | Export equals generation less storage and curtailment, exactly | `test_energy_balance_closes_every_period` |

### Metrics

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-21 | Compare markets | `tb_spread(prices, 4)` | TB2 is never below TB4; an impossible window raises | `test_metrics.py::test_shorter_windows_capture_wider_spreads` |
| UAT-22 | Adjust for efficiency correctly | `tb_spread(..., round_trip=)` | The correction scales with the charging price, not the spread | `test_efficiency_adjustment_scales_with_the_charging_price_not_the_spread` |
| UAT-23 | Keep the benchmark in its place | TB4 against the LP | A perfect-foresight schedule comes in below the unadjusted benchmark | `test_tb_spread_bounds_what_a_real_battery_achieves` |
| UAT-24 | State the investment case | `RevenueStack(...)` | Normalizes to USD per MW-year and per MWh-year | `test_revenue_stack_normalizes_by_nameplate` |

## Exit criteria for a release

- [ ] Every scenario above passes on a clean checkout
- [ ] Every scenario's traced test passes on Python 3.11 and 3.12
- [ ] The quickstart in `README.md` runs end to end without edits
- [ ] Example scripts and notebooks execute top to bottom
- [ ] No scenario depends on network access, credentials, or a GPU

## Defect classification

| Severity | Definition | Response |
|---|---|---|
| S1 | Produces a wrong number without error | Fix before any other work; add a regression test naming the wrong value |
| S2 | Documented workflow fails | Fix in the next patch release |
| S3 | Confusing API or documentation gap | Scheduled |
| S4 | Cosmetic | Backlog |

S1 is separated from the rest deliberately: in numerical software, the
dangerous failure is the one that returns a plausible answer.
