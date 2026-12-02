# User acceptance testing

UAT here means: *can a competent user, reading only the documentation, reach
the documented outcome?* Each scenario below states the goal, the steps, and
the observable acceptance criterion. Every one is backed by an automated test
so the document cannot quietly go stale.

## How to run the acceptance suite

```bash
pip install -e ".[dev]"
pytest -q
```

Scenario coverage is traced to tests in the table's final column.

## Scenarios

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-01 | Specify a battery | `BatterySpec(power_mw, energy_mwh, ...)` | Rejects impossible efficiencies and SOC limits | `tests/test_battery.py` |
| UAT-02 | Compute the revenue upper bound | `perfect_foresight(prices, spec)` | Buys low, sells high, never violates power or energy limits | `tests/test_dispatch.py` |
| UAT-03 | Price degradation into dispatch | `cycle_cost=` from `DegradationModel` | Higher cycle cost strictly reduces throughput | `tests/test_dispatch.py` |
| UAT-04 | Co-optimise ancillary services | `products=ERCOT_PRODUCTS` | Awards respect headroom and energy sufficiency | `tests/test_ancillary.py` |
| UAT-05 | Hedge against price uncertainty | `stochastic_dispatch(da, scenarios, spec)` | Value of the stochastic solution is non-negative | `tests/test_stochastic.py` |
| UAT-06 | Run an operable policy | `RollingIntrinsic(...).run(prices, spec)` | Settles at realised prices; respects all physical limits | `tests/test_policies.py` |
| UAT-07 | Measure forecast value | Backtest with ensembles of varying skill | Capture rate increases monotonically with forecast skill | `tests/test_policies.py` |
| UAT-08 | Sweep a fleet in parallel | `run_sweep(cases, runner, n_jobs=12)` | Results identical to serial execution | `tests/test_studies.py` |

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
