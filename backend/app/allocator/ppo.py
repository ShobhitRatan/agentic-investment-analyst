"""PPO training of the portfolio agent (Stable-Baselines3). The only module here that imports PyTorch."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from app.allocator.panel import ACTIONS, OBSERVATIONS, RISKS, Panel, observe, portfolio
from app.allocator.policy import StateScaler
from app.data.markets import MarketProfile
from app.rl.policy import Layers

HOLD = {"M": 21, "W": 5, "D": 1}  # sessions between decisions
YEAR = 252  # sessions in an episode
N_ENVS = 16
LAG = 1  # as in app.portfolio.backtest: decided after the close of t, bought at the close of t+1
DROP_SHARE = 0.3  # of the stocks, hidden at random each episode so no single winner can be memorized
# Penalty per unit of variance. A careful investor gives up more return for a smoother ride.
RISK_AVERSION = {"conservative": 8.0, "moderate": 4.0, "aggressive": 2.0}
REWARD_SCALE = 100.0
SB3_PARAMS = ("n_steps", "batch_size", "n_epochs", "learning_rate", "gae_lambda", "ent_coef", "clip_range")


class Book:
    """One portfolio held between decisions."""

    def __init__(self, stocks: int) -> None:
        self.held = np.zeros(stocks)

    def hold(
        self, panel: Panel, t: int, target: np.ndarray, one_side: float, cash_daily: float, hold: int
    ) -> np.ndarray:
        """Daily net returns of buying `target` at the close of t + LAG and keeping it for `hold` sessions."""
        names = np.flatnonzero(target)
        period = panel.returns[t + LAG + 1 : t + LAG + 1 + hold][:, names]
        growth = np.cumprod(1 + period, axis=0)
        cash = (1 - target.sum()) * (1 + cash_daily) ** np.arange(1, len(period) + 1)
        value = growth @ target[names] + cash
        daily: np.ndarray = value / np.concatenate([[1.0], value[:-1]]) - 1
        daily[0] -= np.abs(target - self.held).sum() * one_side
        self.held = np.zeros_like(self.held)
        self.held[names] = growth[-1] * target[names] / value[-1]
        return daily


class AllocatorEnv(VecEnv):
    """Each account runs one risk level for a random year of the training days.

    Reward: risk-adjusted return after costs, minus what the fixed rule earned on the same days. The rule
    does not depend on the agent, so subtracting it only removes the market's noise.
    """

    def __init__(
        self, panel: Panel, first: int, last: int, profile: MarketProfile, seed: int, every: str = "M"
    ) -> None:
        self.hold = HOLD[every]
        self.episode = YEAR // self.hold
        self.panel, self.first, self.last = panel, first, last - self.episode * self.hold
        if self.last <= self.first:
            raise ValueError("Not enough training days")
        self.state = StateScaler.fit(panel.state[first:last]).transform(panel.state)
        self.cash_daily = profile.risk_free_fallback / 252
        self.one_side = profile.round_trip_cost_bps / 2 / 10_000
        self.rng = np.random.default_rng(seed)
        stocks = len(panel.symbols)
        self.t = np.zeros(N_ENVS, dtype=int)
        self.age = np.zeros(N_ENVS, dtype=int)
        self.risk = np.arange(N_ENVS) % len(RISKS)
        self.previous = np.zeros((N_ENVS, ACTIONS))
        self.allowed = np.ones((N_ENVS, stocks), dtype=bool)
        self.mine = [Book(stocks) for _ in range(N_ENVS)]
        self.rule = [Book(stocks) for _ in range(N_ENVS)]
        self.actions = np.zeros((N_ENVS, ACTIONS))
        box = gym.spaces.Box(-1.0, 1.0, (ACTIONS,), np.float32)
        super().__init__(N_ENVS, gym.spaces.Box(-np.inf, np.inf, (OBSERVATIONS,), np.float32), box)

    def _restart(self, i: int) -> None:
        self.t[i] = self.rng.integers(self.first, self.last)
        self.age[i] = 0
        self.risk[i] = self.rng.integers(len(RISKS))
        self.previous[i] = 0.0
        self.allowed[i] = self.rng.random(len(self.panel.symbols)) >= DROP_SHARE
        self.mine[i], self.rule[i] = Book(len(self.panel.symbols)), Book(len(self.panel.symbols))

    def _observe(self) -> np.ndarray:
        return observe(self.state[self.t], self.risk.tolist(), self.previous)

    def reset(self) -> np.ndarray:
        for i in range(N_ENVS):
            self._restart(i)
        return self._observe()

    def step_async(self, actions: np.ndarray) -> None:
        self.actions = np.clip(actions, -1, 1)

    def _worth(self, daily: np.ndarray, risk: str) -> float:
        excess = daily - self.cash_daily
        return float(excess.sum() - 0.5 * RISK_AVERSION[risk] * (excess**2).sum())

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        reward = np.zeros(N_ENVS, dtype=np.float32)
        for i in range(N_ENVS):
            t, risk = int(self.t[i]), RISKS[int(self.risk[i])]
            worth = []
            for book, action in ((self.mine[i], self.actions[i]), (self.rule[i], np.zeros(ACTIONS))):
                target = portfolio(self.panel, t, action, risk, self.allowed[i])
                daily = book.hold(self.panel, t, target, self.one_side, self.cash_daily, self.hold)
                worth.append(self._worth(daily, risk))
            reward[i] = REWARD_SCALE * (worth[0] - worth[1])
        self.previous = self.actions.copy()
        self.t += self.hold
        self.age += 1
        done = self.age >= self.episode
        infos: list[dict[str, Any]] = [{} for _ in range(N_ENVS)]
        if done.any():
            final = self._observe()
            for i in np.flatnonzero(done).tolist():
                infos[i] = {"terminal_observation": final[i], "TimeLimit.truncated": True}
                self._restart(i)
        return self._observe(), reward, done, infos

    def close(self) -> None: ...

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        return [getattr(self, attr_name, None)] * N_ENVS

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name: str, *args: Any, indices: Any = None, **kwargs: Any) -> list[Any]:
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class: Any, indices: Any = None) -> list[bool]:
        return [False] * N_ENVS


def train_network(
    panel: Panel, first: int, last: int, profile: MarketProfile, seed: int, params: Mapping[str, Any]
) -> Layers:
    """Decisions from day `first`; every return used is earned by day `last` - 1."""
    torch.set_num_threads(1)
    env = AllocatorEnv(panel, first, last - LAG - 1, profile, seed, params["every"])
    model = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        device="cpu",
        verbose=0,
        gamma=1 - HOLD[params["every"]] / params["horizon_days"],
        policy_kwargs={
            "net_arch": [params["width"]] * params["depth"],
            "activation_fn": torch.nn.Tanh,
            "log_std_init": params["log_std_init"],
        },
        **{k: params[k] for k in SB3_PARAMS},
    )
    model.learn(total_timesteps=params["steps"])
    linear: list[Any] = [
        *(m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)),
        model.policy.action_net,
    ]
    return [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in linear]
