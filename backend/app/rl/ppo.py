"""PPO training (Stable-Baselines3). The only module that imports PyTorch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from app.rl.data import MARKET_FEATURES, Scaler
from app.rl.policy import Layers
from app.rl.simulator import ACCOUNT_FEATURES, POSITIONS, Accounts, Economics

EPISODE = 252
N_ENVS = 32

SB3_PARAMS = ("n_steps", "batch_size", "n_epochs", "learning_rate", "gae_lambda", "ent_coef", "clip_range")


TrainingArrays = tuple[np.ndarray, np.ndarray, np.ndarray]  # features, next returns, rows per stock


def training_arrays(rows: pd.DataFrame, scaler: Scaler) -> TrainingArrays:
    rows = rows[rows["next_return"].notna()]
    sizes = rows.groupby(level="ticker", sort=False).size().to_numpy()
    return scaler.transform(rows), rows["next_return"].to_numpy(dtype=float), sizes


class SizingEnv(VecEnv):
    """Each account trades a random stock over a random one-year window."""

    def __init__(self, data: TrainingArrays, econ: Economics, seed: int) -> None:
        self.features, self.returns, sizes = data
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        keep = sizes > EPISODE
        if not keep.any():
            raise ValueError(f"No stock has more than {EPISODE} training rows")
        self.first, self.last = starts[keep], (starts + sizes)[keep] - EPISODE - 1
        self.rng = np.random.default_rng(seed)
        self.accounts = Accounts(N_ENVS, econ)
        self.index = np.zeros(N_ENVS, dtype=int)
        self.age = np.zeros(N_ENVS, dtype=int)
        self.actions = np.zeros(N_ENVS, dtype=int)
        size = len(MARKET_FEATURES) + ACCOUNT_FEATURES
        super().__init__(
            N_ENVS, gym.spaces.Box(-np.inf, np.inf, (size,), np.float32), gym.spaces.Discrete(len(POSITIONS))
        )

    def _restart(self, which: np.ndarray) -> None:
        n = int(which.sum())
        stock = self.rng.integers(len(self.first), size=n)
        self.index[which] = self.rng.integers(self.first[stock], self.last[stock] + 1)
        self.age[which] = 0
        self.accounts.reset(which)

    def _observe(self) -> np.ndarray:
        return self.accounts.observe(self.features[self.index])

    def reset(self) -> np.ndarray:
        self._restart(np.ones(N_ENVS, dtype=bool))
        self.age[:] = self.rng.integers(EPISODE, size=N_ENVS)  # so accounts do not all end together
        return self._observe()

    def step_async(self, actions: np.ndarray) -> None:
        self.actions = actions

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        reward = self.accounts.step(POSITIONS[self.actions], self.returns[self.index])
        self.age += 1
        done = self.age >= EPISODE
        infos: list[dict[str, Any]] = [{} for _ in range(N_ENVS)]
        self.index += 1  # windows end one row before a stock's data does, so this row exists
        if done.any():
            final = self._observe()
            for i in np.flatnonzero(done):
                infos[i] = {"terminal_observation": final[i], "TimeLimit.truncated": True}
            self._restart(done)
        return self._observe(), reward.astype(np.float32), done, infos

    def close(self) -> None: ...

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        return [getattr(self, attr_name, None)] * N_ENVS

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name: str, *args: Any, indices: Any = None, **kwargs: Any) -> list[Any]:
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class: Any, indices: Any = None) -> list[bool]:
        return [False] * N_ENVS


def _layers(model: PPO) -> Layers:
    linear: Sequence[Any] = [
        *(m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)),
        model.policy.action_net,
    ]
    return [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in linear]


def train_network(
    rows: pd.DataFrame, scaler: Scaler, econ: Economics, seed: int, params: Mapping[str, Any]
) -> Layers:
    """`params` has the keys of app.rl.train.DEFAULT_PARAMS."""
    return train_on_arrays(training_arrays(rows, scaler), econ, seed, params)


def train_on_arrays(data: TrainingArrays, econ: Economics, seed: int, params: Mapping[str, Any]) -> Layers:
    torch.set_num_threads(1)  # networks are tiny; run several trainings side by side instead
    env = SizingEnv(data, replace(econ, risk_aversion=params["risk_aversion"]), seed)
    network = {"net_arch": [params["width"]] * params["depth"], "activation_fn": torch.nn.Tanh}
    options = {k: params[k] for k in SB3_PARAMS}
    if params.get("lr_decay"):
        start = params["learning_rate"]
        options["learning_rate"] = lambda left: start * left  # `left` goes from 1 to 0
    model = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        device="cpu",
        verbose=0,
        gamma=1 - 1 / params["horizon_days"],
        policy_kwargs=network,
        vf_coef=params.get("vf_coef", 0.5),
        max_grad_norm=params.get("max_grad_norm", 0.5),
        **options,
    )
    model.learn(total_timesteps=params["steps"])
    return _layers(model)
