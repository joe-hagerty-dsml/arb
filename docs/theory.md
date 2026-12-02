# Mathematical reference

Every optimisation problem, cost model and metric in `arb`, stated precisely.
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

### 2.1 Why state of charge is a variable

$e_t$ could be eliminated by substitution, making each SOC bound a cumulative
sum of all prior decisions. That produces a dense lower-triangular constraint
block with $O(n^2)$ non-zeros: a two-year hourly horizon needs roughly
**19.6 GB** and does not complete. Carrying $e_t$ explicitly makes the
constraint matrix sparse with $O(n)$ non-zeros and turns the SOC limits into
plain variable bounds. Same optimum, **0.19 GB** peak memory.

### 2.2 The terminal constraint matters

Without $e_n = s_{\text{end}}E$, the optimiser sells whatever it started with.
On flat prices that is pure profit with no arbitrage in it — the asset is
simply liquidating inventory. Storage studies reporting healthy revenue in
flat markets are often booking exactly this. `arb` leaves the constraint
optional and documents the consequence; `test_unconstrained_run_liquidates_initial_inventory`
pins the behaviour so it cannot be mistaken for a bug.

### 2.3 Why this is the right denominator

Perfect foresight is the supremum over all non-anticipative policies on the
same prices, physics and cost assumptions. Reporting a strategy as a fraction
of it — the **capture rate** (§6) — removes price level, volatility and asset
size from the comparison, which raw dollars do not.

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
the rainflow problem, standardised as ASTM E1049-85. `arb` implements the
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

### 4.3 From a curve to a linear cost

The dispatch problem is an LP and cannot carry a non-linear fade curve, so it
takes a single marginal rate. At reference depth $\delta$:

$$
\lambda = \frac{1}{N(\delta)}\cdot\frac{C_{\text{replace}}}{\delta E}
\quad \text{USD/MWh discharged}
$$

Optimise with $\lambda$, then count the *realised* schedule with rainflow to
see what the dispatch actually cost. Using a single rate inside the optimiser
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
against mean prices, then re-optimises recourse. $\mathrm{VSS} \ge 0$ always;
a near-zero value is itself a finding — it says the uncertainty does not
change the decision.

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

### 6.2 What it is for

Capture rate converts forecasting improvements into money. Measured here, over
30 days on a 25 MW / 100 MWh battery:

| forecast | CRPS | capture |
|---|---|---|
| perfect | 0.00 | 100.0% |
| ensemble $\sigma = 10$ | 2.55 | 99.1% |
| ensemble $\sigma = 40$ | 10.20 | 86.4% |
| persistence (point) | — | 41.9% |

Monotone in forecast skill, and the gap between a point forecast and an
ensemble of comparable central accuracy is the value of knowing the
*distribution*.

---

## Bibliography

1. ASTM E1049-85 (2017). *Standard Practices for Cycle Counting in Fatigue Analysis*. ASTM International.
2. Birge, J. R., & Louveaux, F. (2011). *Introduction to Stochastic Programming* (2nd ed.). Springer. — two-stage recourse, VSS.
3. Sioshansi, R., Denholm, P., Jenkin, T., & Weiss, J. (2009). Estimating the value of electricity storage in PJM. *Energy Economics*, 31(2), 269–277.
4. Xu, B., Oudalov, A., Ulbig, A., Andersson, G., & Kirschen, D. S. (2018). Modeling of Lithium-Ion Battery Degradation for Cell Life Assessment. *IEEE Transactions on Smart Grid*, 9(2), 1131–1140.
5. ERCOT (2024). *Nodal Protocols*, Section 6: Adjustment Period and Real-Time Operations — ancillary service definitions and qualification.
6. Huangfu, Q., & Hall, J. A. J. (2018). Parallelizing the dual revised simplex method. *Mathematical Programming Computation*, 10, 119–142. — the HiGHS solver.
7. Dupačová, J., Gröwe-Kuska, N., & Römisch, W. (2003). Scenario reduction in stochastic programming. *Mathematical Programming*, 95, 493–511.
