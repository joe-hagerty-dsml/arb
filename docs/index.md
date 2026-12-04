# `arb` documentation

**Degradation-aware battery dispatch, scored the way the industry argues about it: percent of perfect-foresight revenue captured.**

| Document | What it covers |
|---|---|
| [Getting started](getting-started.md) | Install, first dispatch, reading capture rate |
| [User guide](user-guide.md) | Batteries, solvers, policies, backtests, risk, co-location, metrics |
| [Mathematical reference](theory.md) | LP formulations, degradation, stochastic and mean-CVaR programs, co-location, benchmarks |
| [User acceptance tests](uat.md) | Scenarios, criteria and traceability |
| [Development lifecycle](sdlc.md) | Branching, verification, release policy |
| [Architecture](ARCHITECTURE.md) | Module boundaries and design rationale |
| [Roadmap](ROADMAP.md) | What is planned and in what order |

Runnable notebooks:

1. [Dispatch and capture rate](../examples/notebooks/01_dispatch_and_capture.ipynb)
2. [Risk and co-location](../examples/notebooks/02_risk_and_colocation.ipynb)

## Reading order

If you are **evaluating whether this is useful**, read
[theory §7.3](theory.md#73-what-the-frontier-looks-like) for what tail
protection costs, and [§8.2](theory.md#82-grid-charging-is-restricted) for what
the investment tax credit's charging rule costs a co-located project.

If you are **about to use it**, read [getting started](getting-started.md),
then the three subsections of the user guide covering the mistakes that
actually happen: `commit_h` and what risk aversion can reach (§9.2), passing a
cycle cost when a ratio constraint binds (§10.1), and what TB spreads do and
do not mean (§11).

## Conventions used throughout

- **Units are stated** on every physical quantity. Prices are USD/MWh, power
  is MW, energy is MWh, time is UTC.
- **Mathematics is given in full** where a result is not obvious, with a
  citation to the source rather than a hand wave.
- **Every number in the documentation is reproducible** by a script in the
  repository - `docs/figures/make_figures.py` or the test suite. None are
  quoted from memory, and the figures regenerate byte-for-byte.
- **Caveats are stated where the result is.** Where a method wins, the
  documentation says so; where it stops winning, or where a constraint can be
  gamed, it says that too.
