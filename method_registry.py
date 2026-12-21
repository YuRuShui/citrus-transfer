"""Controller registry and model factories for citrus transfer."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict
from value_records import immutable_record
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch as th
from gymnasium.spaces.utils import flatdim
from stable_baselines3 import PPO

from policy_observation import (
    OBSERVATION_VERSION_94,
    OBSERVATION_VERSION_97,
    MechanicsState,
    PolicyObservationWrapper,
)
from simulation_runtime import make_transfer_env
from mechanics_aware_residual import (
    MechanicsRiskAttenuationConfig,
    MechanicsAwareResidualWrapper,
)
from recurrent_policy import build_recurrent_model
from residual_ppo_wrapper import ResidualActionWrapper
from paper_paths import ROOT, OBSERVER_MODEL_DIR, FORMAL_SEEDS
from training_curriculum import _load_protocol as load_training_config


@immutable_record
class ControlMethod:
    method: str
    parent_method: str
    kind: str
    reward_profile: str
    observation_dimension: int
    observation_version: str
    residual_kind: str
    risk_reward: bool
    soft_attenuation: bool
    policy_risk_vector: bool
    recovery: bool
    recurrent: bool


METHODS: tuple[ControlMethod, ...] = (
    ControlMethod("FFC", "FFC", "non_learning", "transfer_reward", 89, "basic_observation_89d", "none", False, False, False, False, False),
    ControlMethod("D-PPO", "D-PPO", "learning", "transfer_reward", 94, OBSERVATION_VERSION_94, "none", False, False, False, False, False),
    ControlMethod("R-PPO", "R-PPO", "learning", "transfer_reward", 94, OBSERVATION_VERSION_94, "ordinary", False, False, False, False, False),
    ControlMethod("MR-PPO", "MR-PPO", "learning", "transfer_reward", 97, OBSERVATION_VERSION_97, "mechanics_aware", False, True, True, False, False),
    ControlMethod("LMRPPO", "MR-PPO", "learning", "transfer_reward", 97, OBSERVATION_VERSION_97, "mechanics_aware", False, True, True, False, True),
    ControlMethod("L-R-PPO", "R-PPO", "learning", "transfer_reward", 94, OBSERVATION_VERSION_94, "ordinary", False, False, False, False, True),
)
LEARNING_METHODS = tuple(item.method for item in METHODS if item.kind == "learning")
ALL_METHODS = tuple(item.method for item in METHODS)


def registry_by_method() -> dict[str, ControlMethod]:
    return {item.method: item for item in METHODS}


def _load_safety_config() -> dict[str, Any]:
    return json.loads(
        (ROOT / "docs" / "residual_safety_config.json").read_text(encoding="utf-8")
    )


def _attenuation_config(safety_config: dict[str, Any]) -> MechanicsRiskAttenuationConfig:
    safety = safety_config["safety"]
    return MechanicsRiskAttenuationConfig(
        soft_creep_rate_gain=float(safety["soft_creep_rate_gain"]),
        soft_loading_rate_gain=float(safety["soft_loading_rate_gain"]),
        soft_concentration_gain=float(safety["soft_concentration_gain"]),
        minimum_global_positive_gain=float(safety["minimum_global_positive_gain"]),
        minimum_channel_concentration_gain=float(safety["minimum_channel_concentration_gain"]),
    )


def make_method_env(
    method: str,
    split: str = "train",
    *,
    observer_model_dir: Path | None = None,
    observer_device: str = "auto",
    max_episode_seconds: float = 20.0,
    mesh_dir: Path | None = None,
) -> gym.Env:
    """Construct the selected controller and its observation space."""

    spec = registry_by_method().get(method)
    if spec is None:
        raise ValueError(f"unknown control method: {method}")
    base: gym.Env = make_transfer_env(
        split,
        max_episode_seconds=max_episode_seconds,
        damage_lambda=1.0,
        mesh_dir=mesh_dir,
    )
    if spec.kind == "non_learning":
        if flatdim(base.observation_space) != 89 or base.action_space.shape != (12,):
            base.close()
            raise RuntimeError("Unexpected observation or action space for FFC")
        return base

    model_dir = Path(observer_model_dir or OBSERVER_MODEL_DIR)
    safety_config = _load_safety_config()
    state = MechanicsState(
        model_dir,
        device=observer_device,
        axiality_mode="estimated",
        minimum_loaded_force_N=float(safety_config["reward"]["minimum_loaded_force_N"]),
    )
    training_config = load_training_config()
    method_config = training_config["method_definitions"][spec.parent_method]
    common = {
        "base_controller": "FFC",
        "raw_residual_limit": float(method_config.get("raw_residual_limit", 40.0)),
        "speed_residual_limit": float(method_config.get("speed_residual_limit", 100.0)),
    }
    if spec.residual_kind == "ordinary":
        base = ResidualActionWrapper(base, **common)
    elif spec.residual_kind == "mechanics_aware":
        base = MechanicsAwareResidualWrapper(
            base,
            mechanics_state=state,
            attenuation_config=_attenuation_config(safety_config),
            **common,
        )
    elif spec.residual_kind != "none":
        base.close()
        raise RuntimeError(f"unsupported residual kind: {spec.residual_kind}")
    env = PolicyObservationWrapper(
        base,
        state,
        include_risk=spec.policy_risk_vector,
    )
    if flatdim(env.observation_space) != spec.observation_dimension:
        env.close()
        raise RuntimeError(
            f"{method} observation dimension mismatch: "
            f"{flatdim(env.observation_space)} != {spec.observation_dimension}"
        )
    if env.action_space.shape != (12,):
        env.close()
        raise RuntimeError(f"{method} action shape changed")
    return env


def build_model(env: gym.Env, method: str, seed: int, *, device: str = "auto"):
    """Initialize a PPO or recurrent PPO policy for training."""

    spec = registry_by_method().get(method)
    if spec is None or spec.kind != "learning":
        raise ValueError("build_model requires a learning method")
    if int(seed) not in FORMAL_SEEDS:
        raise ValueError("Training seed must be between 10 and 19")
    if spec.recurrent:
        return build_recurrent_model(env, seed=int(seed), device=device)
    protocol = load_training_config()
    ppo = protocol["ppo"]
    return PPO(
        ppo["policy"],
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
        policy_kwargs={
            "net_arch": copy.deepcopy(ppo["net_arch"]),
            "activation_fn": th.nn.Tanh,
            "log_std_init": float(ppo["log_std_init"]),
        },
        verbose=0,
    )
