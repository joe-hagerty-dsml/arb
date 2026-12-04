# Mathematical reference

Every optimization problem, cost model and metric in `arb`, stated precisely.
Formulations are given in full because the difference between a defensible
storage revenue number and a misleading one is usually a single omitted
constraint.

**Notation.** Periods $t = 1,\dots,n$ of length $\Delta t$ (one hour unless
stated). Charge power $c_t \ge 0$, discharge power $d_t \ge 0$, both in MW.
Energy $e_t$ in MWh. Prices $p_t$ in USD/MWh.

---

## 1. The battery

| Symbol | Meaning | Units |
|---|---|---|
| $P$ | rated power | MW |
| $E$ | usable energy capacity | MWh |
| $\eta_c,\ \eta_d$ | one-way charge / discharge efficiency | — |
| $\underline{s},\ \overline{s}$ | state-of-charge limits (fractions) | — |

Round-trip efficiency is $\eta_{rt} = \eta_c\eta_d$; duration is $E/P$ hours.

### 1.1 State of charge

$$
e_t = e_{t-1} + \eta_c c_t \Delta t - \frac{d_t \Delta t}{\eta_d},
\qquad \underline{s}E \le e_t \le \overline{s}E
$$

Efficiency is charged on **both** legs. A formulation that applies
$\eta_{rt}$ once, on discharge only, understates the energy required to
deliver a given MWh and overstates revenue.

---

## 2. Perfect foresight: the denominator

$$
\begin{aligned}
\max_{c,d,e}\quad & \sum_{t=1}^{n} p_t (d_t - c_t)\Delta t \;-\; \lambda \sum_{t=1}^{n} d_t \Delta t \\
\text{s.t.}\quad
& e_t - e_{t-1} - \eta_c c_t \Delta t + \frac{d_t\Delta t}{\eta_d} = 0 && t = 1,\dots,n \\
& 0 \le c_t \le P,\quad 0 \le d_t \le P \\
& \underline{s}E \le e_t \le \overline{s}E \\
& e_n = s_{\text{end}} E && \text{(optional)}
\end{aligned}
$$

$\lambda$ is the marginal degradation cost in USD/MWh discharged (§4.3).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dispatch-schedule-dark.svg">
  <img alt="Three stacked panels over 72 hours: price, charge and discharge power, and state of charge. The battery charges in the overnight troughs, discharges into the evening peaks, and its state of charge walks between the usable limits once per day." src="figures/dispatch-schedule-light.svg">
</picture>

Three days of the solved program. Charging clusters in the overnight troughs,
discharge into the evening peaks, and the state of charge traverses the usable
band roughly once per day — the characteristic signature of a four-hour asset
on a diurnal price shape. The number of traversals per day is what the
degradation term in the objective is holding down.

### 2.1 Why state of charge is a variable

$e_t$ could be eliminated by substitution, making each SOC bound a cumulative
sum of all prior decisions. That produces a dense lower-triangular constraint
block with $O(n^2)$ non-zeros: a two-year hourly horizon needs roughly
**19.6 GB** and does not complete. Carrying $e_t$ explicitly makes the
constraint matrix sparse with $O(n)$ non-zeros and turns the SOC limits into
plain variable bounds. Same optimum, **0.19 GB** peak memory.

### 2.2 The terminal constraint matters

Without $e_n = s_{\text{end}}E$, the optimizer sells whatever it started with.
On flat prices that is pure profit with no arbitrage in it — the asset is
simply liquidating inventory. Storage studies reporting healthy revenue in
flat markets are often booking exactly this. `arb` leaves the constraint
optional and documents the consequence; `test_unconstrained_run_liquidates_initial_inventory`
pins the behavior so it cannot be mistaken for a bug.

### 2.3 Why this is the right denominator

Perfect foresight is the supremum over all non-anticipative policies on the
same prices, physics and cost assumptions. Reporting a strategy as a fraction
of it — the **capture rate** (§6) — removes price level, volatility and asset
size from the comparison, which raw dollars do not.

### 2.4 The dual tells you the water value

The state-of-charge balance is an equality constraint, so it carries a dual
variable $\lambda_t$ with units of USD/MWh. Writing the Lagrangian of the
program in §2 and differentiating with respect to $e_t$ gives the relation
between consecutive duals,

$$
\lambda_t - \lambda_{t+1} = \mu^{\text{hi}}_t - \mu^{\text{lo}}_t
$$

where $\mu^{\text{hi}}_t, \mu^{\text{lo}}_t \ge 0$ are the multipliers on the
upper and lower state-of-charge bounds. Three readings follow directly:

- **In the interior**, where neither bound binds, both multipliers are zero and
  $\lambda_t = \lambda_{t+1}$. Stored energy has the same marginal value in
  consecutive periods, which is why the optimizer is indifferent about *when*
  it moves energy within an unconstrained stretch.
- **At the upper bound**, $\mu^{\text{hi}}_t > 0$ and the value of stored
  energy steps down: the battery is full and additional energy is worthless.
- $\lambda_t$ is the **water value** of hydro scheduling, transplanted. It is
  the price at which the asset is indifferent between selling now and holding.

This matters practically because $\lambda_t$ is what a rolling policy
approximates when it truncates its horizon. A lookahead that ends before the
next price peak implicitly sets $\lambda_T = 0$, telling the optimizer that
energy held at the horizon is worthless — which is exactly the horizon
truncation visible as the small gap between a perfect forecast and 100% capture
in §6.2.

---

## 3. Ancillary services

Let $\mathcal{K}$ index products, each with direction $\delta_k \in \{+,-\}$,
sustained-deployment requirement $D_k$ hours, clearing price $\pi_{k,t}$, and
expected deployed fraction $\phi_k$. Awards $u_{k,t} \ge 0$ are capacities in MW.

### 3.1 Objective contribution

$$
\sum_{k \in \mathcal{K}}\sum_{t} \Big(\pi_{k,t} + \sigma_k\, p_t \phi_k D_k\Big) u_{k,t},
\qquad \sigma_k = \begin{cases}+1 & \delta_k = +\\ -1 & \delta_k = -\end{cases}
$$

The second term prices the energy expected to be deployed: regulation cycles
continuously, contingency reserve almost never deploys.

### 3.2 Two binding constraints, not one

**Headroom** — committed capacity plus net power inside the inverter rating:

$$
(d_t - c_t) + \sum_{k:\,\delta_k = +} u_{k,t} \le P,
\qquad
(c_t - d_t) + \sum_{k:\,\delta_k = -} u_{k,t} \le P
$$

**Energy sufficiency** — the award must be *deliverable* for its full duration:

$$
e_t - \sum_{k:\,\delta_k=+} \frac{D_k\,u_{k,t}}{\eta_d} \ge \underline{s}E,
\qquad
e_t + \sum_{k:\,\delta_k=-} D_k\,\eta_c\,u_{k,t} \le \overline{s}E
$$

Headroom alone is not enough. A 1-hour battery can offer 25 MW of headroom all
day and cannot *deliver* 25 MW of four-hour Non-Spin for even one hour.
Omitting the energy constraint is the standard way ancillary revenue is
overstated; `test_energy_sufficiency_binds_for_long_duration_products` asserts
the award is capped at $E/(D_k)\cdot\eta_d$.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/energy-sufficiency-dark.svg">
  <img alt="Grouped bars of maximum reserve award against product duration, for one-hour, two-hour and four-hour batteries. At half-hour duration all three reach the 25 MW inverter rating; at four-hour duration the one-hour battery is capped at 6 MW while the four-hour battery still offers 23 MW." src="figures/energy-sufficiency-light.svg">
</picture>

The constraint, solved. At half-hour duration every battery reaches its
inverter rating and headroom is the only binding limit. By four-hour duration
the one-hour battery can offer **6 MW of its 25 MW rating** — its energy is
gone long before the delivery obligation ends — while the four-hour asset
still clears 23 MW. A model with headroom alone would report 25 MW in every
cell of that chart, and the revenue it implied would never be delivered.

The cap follows from the constraint algebraically: with $e_t$ at its maximum,

$$
u_{k,t} \le \frac{(\overline{s} - \underline{s})E\,\eta_d}{D_k}
$$

which for the 1-hour battery at $D_k = 4$ gives
$25 \times 0.92 / 4 \approx 5.8$ MW, the value plotted.

### 3.3 ERCOT products as shipped

| Product | Direction | $D_k$ (h) | $\phi_k$ |
|---|---|---|---|
| RegUp | up | 1.0 | 0.15 |
| RegDn | down | 1.0 | 0.15 |
| RRS | up | 1.0 | 0.02 |
| ECRS | up | 2.0 | 0.05 |
| Non-Spin | up | 4.0 | 0.01 |

These are data, not code. Any market's reserve stack is expressible as a
direction, a duration and a price.

---

## 4. Degradation

### 4.1 Rainflow counting

Capacity fade depends on the *depth* of each charge–discharge cycle, not on
throughput alone. Extracting cycles from an arbitrary state-of-charge path is
the rainflow problem, standardized as ASTM E1049-85. `arb` implements the
four-point form: reduce the path to turning points, then at each window
$(s_1,s_2,s_3,s_4)$ with ranges $r_i = |s_{i+1}-s_i|$, extract a full cycle of
depth $r_2$ when

$$
r_2 \le r_1 \quad\text{and}\quad r_2 \le r_3
$$

removing $s_2,s_3$ and continuing. Unpaired reversals in the residue count as
half cycles.

### 4.2 Depth-dependent fade

Cycle life follows the usual power-law fit to manufacturer DoD curves:

$$
N(\delta) = N_{\text{ref}}\left(\frac{\delta}{\delta_{\text{ref}}}\right)^{-\kappa},
\qquad \kappa \approx 1.9\ \text{for LFP}
$$

Fractional capacity lost by a set of counted cycles $\{(\delta_i, w_i)\}$,
where $w_i \in \{0.5, 1\}$ and $f_{\text{EoL}}$ is the fade defining end of life:

$$
\Delta f = \sum_i w_i \frac{f_{\text{EoL}}}{N(\delta_i)}
$$

Because $\kappa > 1$, ten 10% cycles cost far less than one 100% cycle —
`test_shallow_cycling_is_disproportionately_cheap` asserts a factor of at
least five.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/degradation-dark.svg">
  <img alt="Two panels. Left: cycles to end of life against depth of discharge on a log scale, falling from hundreds of thousands of shallow cycles to 5000 full cycles. Right: the marginal cost per MWh discharged, which rises steeply with depth." src="figures/degradation-light.svg">
</picture>

The left panel is the power law; the right is what the optimizer actually
prices. Note the asymmetry the exponent produces: at 20% depth a cycle costs a
few dollars per MWh, at 80% an order of magnitude more. This is why a
degradation-aware schedule prefers many shallow cycles to few deep ones, and
why a model that charges per MWh of throughput regardless of depth will
recommend the wrong dispatch — it cannot see the difference.

### 4.3 From a curve to a linear cost

The dispatch problem is an LP and cannot carry a non-linear fade curve, so it
takes a single marginal rate. At reference depth $\delta$:

$$
\lambda = \frac{1}{N(\delta)}\cdot\frac{C_{\text{replace}}}{\delta E}
\quad \text{USD/MWh discharged}
$$

Optimize with $\lambda$, then count the *realized* schedule with rainflow to
see what the dispatch actually cost. Using a single rate inside the optimizer
and an exact count outside it is the standard compromise; the alternative is a
mixed-integer or piecewise formulation that costs far more to solve than the
accuracy is worth.

---

## 5. Decision under uncertainty

### 5.1 Two-settlement, two-stage

Day-ahead quantities are committed before real-time prices are known and
settled as a financial position; deviations settle at real time. With
scenarios $s = 1,\dots,S$ of probability $w_s$:

$$
\max_{c^{da},d^{da},\,c^{s},d^{s}}\;
\sum_t p^{da}_t\big(d^{da}_t - c^{da}_t\big)
+ \sum_s w_s \sum_t p^{rt}_{t,s}\Big[\big(d^{s}_t - c^{s}_t\big) - \big(d^{da}_t - c^{da}_t\big)\Big]
- \lambda \sum_s w_s \sum_t d^{s}_t
$$

subject to the physics of §1 **per scenario**. The day-ahead schedule is one
here-and-now decision; physical operation adapts.

### 5.2 Non-anticipativity, and why a rolling policy needs a different program

For a *physical* rolling policy the first $H$ periods must be committed
identically across scenarios:

$$
c^{s}_t = c^{1}_t,\qquad d^{s}_t = d^{1}_t,
\qquad \forall s,\ t \le H
$$

This is what `two_stage_physical` imposes. Using the two-settlement program
instead is a trap worth naming: when $p^{da}_t = \mathbb{E}_s[p^{rt}_{t,s}]$,
the day-ahead position has objective coefficient exactly zero, the solver is
indifferent to it, and the returned schedule is arbitrary. Executing it loses
money and is insensitive to forecast quality — the symptom that exposed it.

### 5.3 Value of the stochastic solution

$$
\mathrm{VSS} = Z_{\text{stoch}} - Z_{\text{EV}}
$$

where $Z_{\text{EV}}$ fixes the first stage to the plan that is optimal
against mean prices, then re-optimizes recourse. $\mathrm{VSS} \ge 0$ always;
a near-zero value is itself a finding — it says the uncertainty does not
change the decision.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/vss-dark.svg">
  <img alt="Overlaid histograms of revenue by scenario for a plan optimized against mean prices and a stochastic plan. The stochastic plan's distribution sits to the right, and its mean is higher." src="figures/vss-light.svg">
</picture>

Both plans face the same sixty futures; only the first-stage decision differs.
Planning on the mean produces a schedule that is adequate in the median
scenario and leaves the scarcity value unharvested, because the mean price
curve contains no spike — averaging a distribution with a rare extreme smooths
the extreme away. The stochastic plan holds charge into the risky hour and is
paid for it in the scenarios where the spike arrives.

### 5.4 Scenario reduction

Deterministic-equivalent size grows linearly in $S$. Reduction by $k$-means
over paths returns $k$ representatives **with probabilities**, preserving
mass. Weights are kept rather than discarded because the tail is the part that
matters: `test_reduction_keeps_the_tail` asserts a rare spike cluster survives.

---

## 6. Capture rate

$$
\mathrm{CR} = \frac{R_{\text{policy}}}{R_{\text{perfect foresight}}}
$$

on identical prices, physics and degradation assumptions.

### 6.1 Blocks must be inventory-matched

Reporting monthly capture requires care. A block entered with a full battery
can beat an oracle that starts at 50%, giving $\mathrm{CR} > 1$ — not skill,
just carried inventory. Each block oracle therefore starts at the policy's
entering SOC and is constrained to its exiting SOC, so the comparison is of
decisions rather than endowments.

### 6.2 Why the bound is one

With the inventory-matched comparison of §6.1, $\mathrm{CR} \le 1$ is not a
convention but a theorem. Let $\Pi$ be the set of schedules feasible for the
block: same battery, same prices, same entering state of charge $s_{\text{in}}$,
same exiting state $s_{\text{out}}$, same degradation rate. The policy's
realized schedule $\pi^\star$ is an element of $\Pi$ by construction — it was
executed, so it satisfies every physical constraint. The oracle solves

$$
R_{\text{pf}} = \max_{\pi \in \Pi} R(\pi) \;\ge\; R(\pi^\star) = R_{\text{policy}}
$$

so the ratio cannot exceed one. The proof also shows exactly how the bound
breaks: if the oracle starts at $s_0 \ne s_{\text{in}}$, then $\pi^\star
\notin \Pi$, the inequality no longer applies, and capture rates above 100%
appear. That was a real defect in this library, fixed in v0.2 and pinned by a
test.

### 6.3 What it is for

Capture rate converts forecasting improvements into money. Measured here, over
30 days on a 25 MW / 100 MWh battery:

| forecast | CRPS | capture |
|---|---|---|
| perfect | 0.00 | 100.0% |
| ensemble $\sigma = 10$ | 2.55 | 99.1% |
| ensemble $\sigma = 40$ | 10.20 | 86.4% |
| persistence (point) | — | 41.9% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/forecast-value-dark.svg">
  <img alt="Capture rate against forecast CRPS. The curve falls monotonically from 100 percent at near-zero CRPS to about 79 percent at a CRPS of 10, with perfect foresight marked as a horizontal reference at 100 percent." src="figures/forecast-value-light.svg">
</picture>

Monotone in forecast skill, which is the property that makes the chart useful
as a business case: it converts a forecasting improvement expressed in
USD/MWh of CRPS into a revenue improvement expressed in dollars. The curve is
also visibly flat near the origin — the first unit of skill is worth far less
than the last — so there is a point beyond which further forecasting effort
stops paying, and this measurement is how you find it.

The gap between a point forecast and an ensemble of comparable central
accuracy is separate, and larger: it is the value of knowing the
*distribution* at all.

---

## 7. Risk: the mean is not the objective

Every solver above maximizes expected revenue. That is correct for an
infinitely diversified owner facing infinitely many repetitions, and wrong for
a single merchant asset with a debt service coverage ratio in its credit
agreement. A schedule earning \$40k on average is not preferable to one
earning \$37k if the first loses \$30k in the worst 5% of outcomes and the
second does not: the first breaches a covenant, and the covenant does not care
about the mean.

### 7.1 Why CVaR, and not VaR

Value at risk is the $(1-\alpha)$ quantile of the revenue distribution. It is
**not convex** in the decision variables, so optimizing it is a mixed-integer
problem, and it is blind to how bad the tail beyond it is — a schedule that
loses \$1 past its VaR and one that loses \$10m score identically.

Conditional value at risk is the mean of that tail. It is coherent in the
sense of Artzner et al. (1999) — monotone, sub-additive, positively
homogeneous, translation invariant — and sub-additivity is the property that
matters operationally: the CVaR of a portfolio of assets never exceeds the sum
of their individual CVaRs, so diversification cannot be penalized by the risk
measure. VaR fails this, and a risk limit written on VaR can therefore punish
a merger of two books that is unambiguously safer.

### 7.2 The linear program

Rockafellar & Uryasev (2000) showed CVaR has an auxiliary representation that
is linear:

$$
\mathrm{CVaR}_\alpha(R) = \max_{\zeta}\;
    \zeta - \frac{1}{1-\alpha}\sum_s w_s\,[\zeta - R_s]_+
$$

and the maximizing $\zeta$ *is* the value at risk, so one program returns
both. Linearizing $[\cdot]_+$ with one non-negative variable per scenario,
$u_s \ge \zeta - R_s$, the objective becomes

$$
\max\;(1-\lambda)\sum_s w_s R_s
     + \lambda\left(\zeta - \frac{1}{1-\alpha}\sum_s w_s u_s\right)
$$

with $\lambda = 0$ recovering the risk-neutral program **exactly** — asserted
against `two_stage_physical` in `test_risk_neutral_reproduces_the_existing_stochastic_solver`,
because the whole frontier is measured relative to that point.

The cost is $S + 1$ extra columns on a problem that already has $O(Sn)$ of
them. The risk measure is nearly free, which is why this formulation won.

One implementation detail that is not in the papers: at $\lambda = 1$ the
objective is indifferent among every schedule achieving the same tail, and an
LP returns whichever vertex it reaches first — frequently one that gives away
thousands of dollars of expected revenue for nothing. A floor of $10^{-6}$ on
the mean weight breaks the tie lexicographically, returning the best mean
among the CVaR-optimal schedules.

### 7.3 What the frontier looks like

A single $\lambda$ is a guess. Sweeping it turns "how risk-averse should we
be" into a question about a curve. On a day of scenarios with a fat upper
tail, 50 MW / 200 MWh, committing the whole day ahead:

| $\lambda$ | E[R] | CVaR$_{90}$ | mean given up | tail gained |
|---|---|---|---|---|
| 0.00 | 11,047 | 6,153 | 0 | 0 |
| 0.20 | 10,980 | 6,570 | 67 | 417 |
| 0.40 | 10,934 | 6,683 | 114 | 530 |
| 0.60 | 10,914 | 6,700 | 133 | 547 |
| 0.75 | 10,880 | 6,714 | 168 | 561 |
| 0.85 | 9,001 | 7,160 | 2,046 | 1,007 |
| 1.00 | 8,233 | 7,260 | 2,815 | 1,108 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/risk-frontier-dark.svg">
  <img alt="Mean-CVaR efficient frontier. Expected revenue falls gently as CVaR rises from 6,150 to about 6,700 dollars, then drops steeply toward the maximum-CVaR point at 7,260." src="figures/risk-frontier-light.svg">
</picture>

The shape is the finding. The first \$530 of tail protection costs \$114 of
expected revenue — a 4.6-to-1 trade, which is close to free and should simply
be taken. Past $\lambda \approx 0.75$ the curve turns: the next \$546 of tail
costs \$2,647, a 0.2-to-1 trade, and that is a judgment call rather than an
optimization. The knee marked on the figure is the tangency with a 45-degree
line — the schedule chosen by a decision-maker exactly indifferent between a
dollar of mean and a dollar of tail.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/revenue-distribution-dark.svg">
  <img alt="Overlaid histograms of scenario revenue for a risk-neutral and a risk-averse schedule. The risk-averse distribution has visibly less mass in the left tail and a slightly lower center, with dashed lines marking each CVaR." src="figures/revenue-distribution-light.svg">
</picture>

### 7.4 Where risk aversion has nothing to do

A caveat that is easy to miss and makes results look broken. **The frontier is
flat when the decision carries no risk.** With `commit_h=1` every period after
the first adapts to the realized scenario, so the only exposure in the
schedule is a single hour of it, and no amount of risk aversion changes much.
A frontier that moved a great deal under full recourse would be evidence that
non-anticipativity was *not* being imposed — which is why
`test_full_recourse_leaves_almost_nothing_to_hedge` asserts the flatness
rather than treating it as a disappointment.

Risk aversion matters in proportion to what is locked in: a day-ahead bid, a
committed ancillary award, a contracted schedule.

### 7.5 Ancillary awards are a first-stage decision

Reserve capacity is sold in a day-ahead auction and the award cannot be
revised once real-time prices are known. `cvar_dispatch` therefore makes the
awards non-anticipative over the whole horizon by default (`as_commit_h`),
while energy recourse adapts after `commit_h`.

Shortening `as_commit_h` lets the model re-bid capacity with hindsight, and
the resulting ancillary revenue is not obtainable. The energy-sufficiency
constraints from §4 carry through unchanged, so a one-hour battery still
cannot sell four-hour reserve no matter how attractive the price —
`test_ancillary_awards_respect_the_energy_sufficiency_limit` checks it at an
absurd \$200/MW-h.

---

## 8. Co-located generation and storage

A battery behind the same interconnection as a solar or wind plant is a
different asset from a standalone battery, and modeling it as one gets the
answer wrong in two directions at once.

### 8.1 The interconnection limit binds

Most co-located projects are over-built relative to their point-of-
interconnection rating, because the interconnection queue is the scarce
resource and the energy is not. A 150 MW plant behind a 100 MW POI spills its
midday peak whether or not a battery is there.

That spill is the battery's first revenue stream, and it is one a standalone
model cannot represent: energy above the POI limit has a marginal value of
**zero**, not the spot price. The LP needs no special handling for this — the
objective is revenue at the point of interconnection, so storing a
megawatt-hour removes it from exports at that hour's price, and when exports
are already saturated that price is irrelevant.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/colocated-day-dark.svg">
  <img alt="Upper panel: generation exceeding a 100 MW interconnection limit through the middle of the day, with exports flat along the limit. Lower panel: the battery charging from the plant through the clipped hours and discharging into the evening peak." src="figures/colocated-day-light.svg">
</picture>

### 8.2 Grid charging is restricted

Under the US investment tax credit, a co-located battery must take at least
75% of its charging energy from the generator in each of its first five years
to retain the full credit (26 CFR 1.48-9); many PPAs and tax-equity
structures forbid grid charging outright. A model that charges from the grid
whenever it is cheap is optimizing a project that would lose its tax credit.

What that constraint is worth, on a 150 MW solar plant with a 50 MW / 200 MWh
battery, a \$10/MWh cycle cost, and uplift measured against the plant alone:

| POI as % of nameplate | spill, MWh | grid charging free | 25% cap | none |
|---|---|---|---|---|
| 50% | 5,816 | +30.5% | +28.8% | +23.5% |
| 70% | 1,766 | +22.8% | +16.9% | +11.6% |
| 100% | 0 | +19.2% | +11.3% | +6.1% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/colocated-uplift-dark.svg">
  <img alt="Grouped bars of revenue uplift over the plant alone, at six interconnection ratios, under three grid-charging rules. Uplift falls as the interconnection widens, and the gap between unrestricted and no grid charging widens with it." src="figures/colocated-uplift-light.svg">
</picture>

Two readings worth having:

- **Uplift rises as the interconnection tightens.** At 50% of nameplate the
  battery adds nearly a third to merchant revenue, most of it from recovering
  spill. At 100% there is no spill, and the uplift is pure arbitrage.
- **The tax-credit constraint costs more where the spill is smaller.** With
  5,816 MWh of free energy available, grid charging is barely needed and the
  cap costs 1.7 points; with no spill at all it costs 7.9. The credit is
  cheapest to keep exactly where the project is most over-built.

### 8.3 A ratio constraint can be gamed, and will be

The grid-charging limit is a share of *total* charging energy, which means a
model with no cost of throughput can relax it by cycling energy pointlessly to
grow the denominator — charging from the plant and discharging in the same
hour, purely to earn the right to charge more from the grid later. On the
documentation's fixture this produced 2,680 MWh of round-tripping that no
operator would ever perform.

The schedule is optimal for the problem as stated, which is what makes it
dangerous: nothing fails, and the revenue number is simply too high. Three
things address it:

1. **A single-inverter constraint**, $c_t + d_t \le P$. Charging and
   discharging share one power conversion system, so bounding each separately
   — which a net-power constraint does — hands the model free capacity it will
   find a use for.
2. **A realistic `cycle_cost`.** Throughput is not free in reality, and once
   it is not free in the model the behavior disappears. The threshold is not a
   constant: it is wherever a wasted round trip costs more than the grid
   charging it unlocks, so it moves with the price spread and with how tightly
   the limit binds.
3. **A warning when it happens anyway.** The library reports the measured
   megawatt-hours of simultaneous charge and discharge and names the remedy,
   rather than choosing a cycle cost on the user's behalf or returning the
   number in silence.

---

## 9. Benchmarks that are quoted without context

### 9.1 TB2 and TB4

The storage industry quotes market opportunity as a top-bottom spread — "ERCOT
West TB4 was \$78/MWh" — computed by sorting each day's prices, averaging the
$n$ highest and $n$ lowest, and differencing. It is a useful way to compare
*markets* and a poor way to evaluate a *strategy*, because it assumes perfect
foresight, ignores state-of-charge continuity across days, ignores power
limits within the hour, and by default ignores efficiency.

The efficiency-adjusted version charges the buy leg at $1/\eta$, since
delivering one megawatt-hour requires buying $1/\eta$ of them. The size of
that correction is $p_{\text{low}}(1/\eta - 1)$ — it scales with the
**charging price**, not with the spread, so a market whose bottom hours are
near zero is barely affected and one whose bottom hours are expensive is
affected a great deal.

What a 4-hour battery actually takes from the benchmark, with perfect
foresight:

| | TB4 | efficiency-adjusted | achieved per MWh discharged |
|---|---|---|---|
| month 1 | 92.31 | 91.24 | 73.59 |
| month 2 | 103.73 | 102.62 | 83.30 |
| month 3 | 59.74 | 58.52 | 43.56 |
| month 4 | 99.23 | 98.14 | 77.87 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/tb-spread-dark.svg">
  <img alt="Grouped bars by month comparing the TB4 benchmark, its efficiency-adjusted version, and the margin per megawatt-hour achieved by the dispatch LP. The achieved bar is roughly a fifth below the benchmark in every month." src="figures/tb-spread-light.svg">
</picture>

Twenty to twenty-seven percent below the benchmark in every month, **and that
is the ceiling** — it is what an oracle takes. A real policy takes less again.
Quoting TB4 as an achievable margin overstates the margin by a quarter to a
third before forecast error is considered at all.

### 9.2 The revenue stack

Merchant storage revenue is quoted per megawatt-year because that is the unit
capital cost comes in: a \$280/kW-year stack against a \$1,400/kW installed
cost is a five-year simple payback, and that sentence is the investment case.
`RevenueStack` carries the split and the normalization together, including the
ancillary share — a number worth watching over time rather than at a point,
since ERCOT's ancillary markets saturated as storage capacity grew, and a pro
forma built on a historical ancillary share is a bet that the saturation
stops.


---

## Bibliography

1. ASTM E1049-85 (2017). *Standard Practices for Cycle Counting in Fatigue Analysis*. ASTM International.
2. Birge, J. R., & Louveaux, F. (2011). *Introduction to Stochastic Programming* (2nd ed.). Springer. — two-stage recourse, VSS.
3. Sioshansi, R., Denholm, P., Jenkin, T., & Weiss, J. (2009). Estimating the value of electricity storage in PJM. *Energy Economics*, 31(2), 269–277.
4. Xu, B., Oudalov, A., Ulbig, A., Andersson, G., & Kirschen, D. S. (2018). Modeling of Lithium-Ion Battery Degradation for Cell Life Assessment. *IEEE Transactions on Smart Grid*, 9(2), 1131–1140.
5. ERCOT (2024). *Nodal Protocols*, Section 6: Adjustment Period and Real-Time Operations — ancillary service definitions and qualification.
6. Huangfu, Q., & Hall, J. A. J. (2018). Parallelizing the dual revised simplex method. *Mathematical Programming Computation*, 10, 119–142. — the HiGHS solver.
7. Dupačová, J., Gröwe-Kuska, N., & Römisch, W. (2003). Scenario reduction in stochastic programming. *Mathematical Programming*, 95, 493–511.
8. Rockafellar, R. T., & Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21–41.
9. Artzner, P., Delbaen, F., Eber, J.-M., & Heath, D. (1999). Coherent measures of risk. *Mathematical Finance*, 9(3), 203–228.
10. Internal Revenue Service. 26 CFR 1.48-9 — Definition of energy property. — the grid-charging share condition for the investment tax credit.
11. Denholm, P., Eichman, J., & Margolis, R. (2017). *Evaluating the Technical and Economic Performance of PV Plus Storage Power Plants*. NREL/TP-6A20-68737. — co-located configurations and interconnection limits.
