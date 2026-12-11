"""A soft actor-critic baseline, scored on the same capture rate.

The point of putting reinforcement learning in this library is not that it
wins. It is that the claim "RL beats classical dispatch" is made constantly
and almost never against a stated denominator, so here it is made to report
the same number as everything else: percent of perfect-foresight revenue,
on the same prices, under the same physics.

SAC is the right family for this problem - continuous action, off-policy,
entropy-regularised so it keeps exploring a reward surface that is flat
almost everywhere and sharply peaked in a handful of hours. It is also, on
a single asset with a one-dimensional action, usually beaten by the rolling
intrinsic policy, and the documentation says so.

Three choices that decide whether the comparison is honest:

**The agent sees what a trader sees.** State is the state of charge, the
hour, and a window of recent prices. It does not see future prices. An
agent handed the forward curve will post a capture rate near the bound and
will have learned nothing.

**The physics is enforced, not learned.** The action is a desired power and
the environment clips it to what the state of charge and the inverter
allow, charging efficiency on both legs. Letting an agent discover the
energy balance by being penalized for violating it trains a worse policy
and reports revenue the asset could not deliver.

**Evaluation is on held-out time.** Training on a period and reporting on
it is the oldest way to beat a benchmark that cannot be beaten.

The agent itself is stable-baselines3's SAC rather than one written here.
That is a deliberate reversal: this module originally carried a hand-rolled
implementation with manual backprop, and it did not learn. It converged on
"discharge at full power always", emptied the battery in the first hours of
every episode and captured 0.5% of the bound.

The temptation at that point is to publish the number, because a chart
showing RL losing badly to a classical policy is a satisfying result. It
would also have been a result about my backpropagation rather than about
reinforcement learning, which is worth nothing. An agent is only a fair
baseline if it is a correct one, so the implementation is a maintained
library and the part written here is the environment - where the physics
lives and where getting it wrong would flatter the agent instead.

Install with ``pip install 'arb[rl]'``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arb.battery import BatterySpec


@dataclass
class DispatchEnv:
    """A battery in a price series, with the physics applied by the env.

    Reward is settlement revenue for the interval less a throughput charge,
    which is the same objective the linear program optimizes, so a
    difference in outcome is a difference in policy rather than in goal.
    """

    prices: np.ndarray
    spec: BatterySpec
    cycle_cost: float = 0.0
    lookback: int = 24
    interval_hours: float = 1.0

    def __post_init__(self) -> None:
        self.prices = np.asarray(self.prices, dtype=float)
        if self.prices.size <= self.lookback + 1:
            raise ValueError("price series shorter than one lookback window")
        self._scale = float(np.nanstd(self.prices)) or 1.0
        self._centre = float(np.nanmean(self.prices))
        self.reset()

    @property
    def usable_mwh(self) -> float:
        return self.spec.energy_mwh * (self.spec.soc_max - self.spec.soc_min)

    def reset(self, t0: int | None = None) -> np.ndarray:
        self.t = self.lookback if t0 is None else max(t0, self.lookback)
        self.soc = 0.5
        self.revenue = 0.0
        self.discharged_mwh = 0.0
        return self.observe()

    def observe(self) -> np.ndarray:
        """State of charge, time of day, and the recent price window.

        Prices are standardised against the series the agent trains on, so
        the same weights transfer to a node with a different price level
        without relearning the scale.
        """
        window = (self.prices[self.t - self.lookback : self.t] - self._centre) / self._scale
        hour = (self.t % 24) / 24.0
        return np.concatenate(
            [
                [self.soc, np.sin(2 * np.pi * hour), np.cos(2 * np.pi * hour)],
                window,
            ]
        )

    def step(self, action: float) -> tuple[np.ndarray, float, bool]:
        """``action`` in [-1, 1]: negative charges, positive discharges."""
        a = float(np.clip(action, -1.0, 1.0))
        power = a * self.spec.power_mw
        dt = self.interval_hours
        energy = self.spec.energy_mwh

        if power >= 0:  # discharging
            room = max(self.soc - self.spec.soc_min, 0.0) * energy
            delivered = min(power * dt, room * self.spec.eta_discharge)
            self.soc -= (delivered / self.spec.eta_discharge) / energy
            self.discharged_mwh += delivered
            gross = delivered * self.prices[self.t]
            reward = gross - self.cycle_cost * delivered
        else:  # charging
            room = max(self.spec.soc_max - self.soc, 0.0) * energy
            taken = min(-power * dt, room / self.spec.eta_charge)
            self.soc += (taken * self.spec.eta_charge) / energy
            reward = -taken * self.prices[self.t]

        self.revenue += reward if power >= 0 else reward
        self.t += 1
        done = self.t >= self.prices.size
        return (self.observe() if not done else np.zeros_like(self.observe())), reward, done


class GymDispatchEnv:
    """:class:`DispatchEnv` behind the Gymnasium interface.

    Built lazily so that importing :mod:`arb.rl` does not require
    gymnasium, and so the environment above stays testable without it.
    """

    def __new__(cls, prices, spec, **kw):
        try:
            import gymnasium as gym
            from gymnasium import spaces
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "the RL baseline needs gymnasium and stable-baselines3: pip install 'arb[rl]'"
            ) from exc

        reward_scale = kw.pop("reward_scale", None)

        class _Env(gym.Env):
            metadata = {"render_modes": []}

            def __init__(self):
                self._inner = DispatchEnv(prices, spec, **kw)
                n = self._inner.observe().size
                self.observation_space = spaces.Box(-np.inf, np.inf, (n,), np.float32)
                self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)
                # Rewards in thousands of dollars destabilise a default-
                # tuned critic, so they are scaled to order one here rather
                # than by retuning the learning rate.
                self._scale = reward_scale or 1.0 / max(
                    float(np.nanstd(prices)) * spec.power_mw, 1.0
                )

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                return self._inner.reset().astype(np.float32), {}

            def step(self, action):
                obs, reward, done = self._inner.step(float(np.asarray(action).ravel()[0]))
                return obs.astype(np.float32), reward * self._scale, done, False, {}

            @property
            def inner(self):
                return self._inner

        return _Env()


def train_sac(
    prices: np.ndarray,
    spec: BatterySpec,
    *,
    timesteps: int = 60_000,
    cycle_cost: float = 0.0,
    lookback: int = 24,
    seed: int = 0,
    verbose: int = 0,
):
    """Train stable-baselines3 SAC on one price series.

    Returns the model. Defaults are SB3's, deliberately: a baseline tuned
    against the evaluation period is not a baseline.
    """
    try:
        from stable_baselines3 import SAC as _SAC
    except ImportError as exc:  # pragma: no cover
        raise ImportError("the RL baseline needs stable-baselines3: pip install 'arb[rl]'") from exc

    env = GymDispatchEnv(prices, spec, cycle_cost=cycle_cost, lookback=lookback)
    model = _SAC("MlpPolicy", env, verbose=verbose, seed=seed)
    model.learn(total_timesteps=timesteps, progress_bar=False)
    return model


def evaluate_sac(
    model, prices: np.ndarray, spec: BatterySpec, *, cycle_cost: float = 0.0, lookback: int = 24
) -> dict[str, float]:
    """Run a trained policy greedily over a held-out series."""
    env = DispatchEnv(prices, spec, cycle_cost=cycle_cost, lookback=lookback)
    obs = env.reset()
    done = False
    actions = []
    while not done:
        action, _ = model.predict(obs.astype(np.float32), deterministic=True)
        a = float(np.asarray(action).ravel()[0])
        actions.append(a)
        obs, _, done = env.step(a)
    acts = np.asarray(actions)
    return {
        "revenue": float(env.revenue),
        "discharged_mwh": float(env.discharged_mwh),
        "final_soc": float(env.soc),
        # Reported because a saturated policy is the characteristic failure
        # and it is invisible in the revenue alone.
        "action_mean": float(acts.mean()),
        "action_std": float(acts.std()),
        "share_saturated": float(np.mean(np.abs(acts) > 0.98)),
    }
