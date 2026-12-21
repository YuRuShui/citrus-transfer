"""Recurrent PPO policy construction and hidden-state management."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch as th
from sb3_contrib import RecurrentPPO
from sb3_contrib.ppo_recurrent.policies import MultiInputLstmPolicy

from recurrent_config import load_recurrent_config


def recurrent_policy_kwargs() -> dict[str, Any]:
    protocol = load_recurrent_config()
    policy = protocol["policy"]
    ppo = protocol["ppo"]
    return {
        "net_arch": list(policy["net_arch"]),
        "activation_fn": th.nn.Tanh,
        "log_std_init": float(ppo["log_std_init"]),
        "lstm_hidden_size": int(policy["lstm_hidden_size"]),
        "n_lstm_layers": int(policy["n_lstm_layers"]),
        "shared_lstm": bool(policy["shared_lstm"]),
        "enable_critic_lstm": bool(policy["enable_critic_lstm"]),
    }


def build_recurrent_model(env, *, seed: int, device: str = "auto") -> RecurrentPPO:
    """Initialize a recurrent PPO policy with the 20 Hz training settings."""

    protocol = load_recurrent_config()
    ppo = protocol["ppo"]
    model = RecurrentPPO(
        MultiInputLstmPolicy,
        env,
        seed=int(seed),
        device=device,
        n_steps=int(ppo["n_steps"]),
        batch_size=int(ppo["batch_size"]),
        learning_rate=float(ppo["learning_rate"]),
        ent_coef=float(ppo["ent_coef"]),
        gamma=float(ppo["gamma"]),
        gae_lambda=float(ppo["gae_lambda"]),
        clip_range=float(ppo["clip_range"]),
        n_epochs=int(ppo["n_epochs"]),
        vf_coef=float(ppo["vf_coef"]),
        max_grad_norm=float(ppo["max_grad_norm"]),
        policy_kwargs=recurrent_policy_kwargs(),
        verbose=0,
    )
    return model


def policy_parameter_count(model: RecurrentPPO) -> int:
    return int(sum(int(parameter.numel()) for parameter in model.policy.parameters()))


class RecurrentPolicyRunner:
    """Keep one hidden-state stream and episode-start mask per VecEnv.

    The runner is evaluation-side glue only.  SB3's RecurrentPPO collector
    owns the equivalent lifecycle during training.  A reset starts a fresh
    state, every subsequent step carries the state forward, and a terminal or
    truncated transition marks the next prediction as an episode start.
    """

    def __init__(self, model: RecurrentPPO, n_envs: int = 1) -> None:
        if int(n_envs) <= 0:
            raise ValueError("recurrent policy runner requires at least one environment")
        self.model = model
        self.n_envs = int(n_envs)
        self.state: tuple[np.ndarray, ...] | None = None
        self.episode_starts = np.ones(self.n_envs, dtype=bool)

    def reset(self, n_envs: int | None = None) -> None:
        if n_envs is not None:
            if int(n_envs) <= 0:
                raise ValueError("recurrent policy reset n_envs must be positive")
            self.n_envs = int(n_envs)
        self.state = None
        self.episode_starts = np.ones(self.n_envs, dtype=bool)

    def predict(self, observation, *, deterministic: bool = True):
        action, state = self.model.predict(
            observation,
            state=self.state,
            episode_start=self.episode_starts,
            deterministic=bool(deterministic),
        )
        self.state = state
        self.episode_starts = np.zeros(self.n_envs, dtype=bool)
        return action

    def mark_done(self, done: bool | np.ndarray) -> None:
        values = np.asarray(done, dtype=bool).reshape(-1)
        if values.size == 1 and self.n_envs != 1:
            values = np.repeat(values, self.n_envs)
        if values.size != self.n_envs:
            raise ValueError("recurrent policy done mask does not match n_envs")
        self.episode_starts = values.copy()

