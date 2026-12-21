"""Fixed, stateless observation normalization for PPO train/evaluation."""

from __future__ import annotations

from typing import Mapping

import gymnasium as gym
import numpy as np
from gymnasium import spaces


NORMALIZATION_VERSION = "fixed_normalization"
NORMALIZATION_CLIP = 5.0


def normalization_config() -> dict[str, object]:
    """Return the serializable normalization contract."""
    return {
        "version": NORMALIZATION_VERSION,
        "clip": NORMALIZATION_CLIP,
        "scales": {
            "fruit_relative_position_m": 0.10,
            "fruit_size_estimate_m": 0.10,
            "fruit_relative_linear_velocity_estimate_m_s": 0.20,
            "fruit_relative_angular_velocity_estimate_rad_s": 5.0,
            "hand_raw_center": 500.0,
            "hand_raw_scale": 500.0,
            "hand_tracking_error_raw": 1000.0,
            "hand_speed_center": 525.0,
            "hand_speed_scale": 475.0,
            "hand_force_gf": 1500.0,
            "hand_force_delta_gf": 500.0,
            "palm_twist_rotation": 5.0,
            "palm_twist_translation": 0.20,
        },
    }


def _clip(value: np.ndarray, low: float = -5.0, high: float = 5.0) -> np.ndarray:
    return np.clip(np.asarray(value, dtype=np.float32), low, high).astype(
        np.float32
    )


def normalize_observation(observation: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Apply the fixed_normalization transform without changing observation keys."""
    result = {
        "fruit_relative_position_m": _clip(
            observation["fruit_relative_position_m"] / 0.10
        ),
        "fruit_relative_rotation_6d": _clip(
            observation["fruit_relative_rotation_6d"], -1.0, 1.0
        ),
        "fruit_size_estimate_m": _clip(
            observation["fruit_size_estimate_m"] / 0.10, 0.0, 5.0
        ),
        "fruit_relative_linear_velocity_estimate_m_s": _clip(
            observation["fruit_relative_linear_velocity_estimate_m_s"] / 0.20
        ),
        "fruit_relative_angular_velocity_estimate_rad_s": _clip(
            observation["fruit_relative_angular_velocity_estimate_rad_s"] / 5.0
        ),
        "hand_actangle_raw": _clip(
            (observation["hand_actangle_raw"] - 500.0) / 500.0, -1.0, 1.0
        ),
        "hand_target_raw": _clip(
            (observation["hand_target_raw"] - 500.0) / 500.0, -1.0, 1.0
        ),
        "hand_tracking_error_raw": _clip(
            observation["hand_tracking_error_raw"] / 1000.0, -1.0, 1.0
        ),
        "hand_speed_command": _clip(
            (observation["hand_speed_command"] - 525.0) / 475.0,
            -1.0,
            1.0,
        ),
        "hand_force_gf": _clip(observation["hand_force_gf"] / 1500.0),
        "hand_force_delta_gf": _clip(
            observation["hand_force_delta_gf"] / 500.0
        ),
        "hand_contact_observed": np.asarray(
            observation["hand_contact_observed"], dtype=np.float32
        ).copy(),
        "palm_twist_world": np.concatenate((
            _clip(observation["palm_twist_world"][:3] / 5.0),
            _clip(observation["palm_twist_world"][3:] / 0.20),
        )).astype(np.float32),
        "previous_action": _clip(
            observation["previous_action"], -1.0, 1.0
        ),
        "supervisor_phase": np.asarray(
            observation["supervisor_phase"], dtype=np.float32
        ).copy(),
        "supervisor_phase_progress": np.asarray(
            observation["supervisor_phase_progress"], dtype=np.float32
        ).copy(),
    }
    return result


def normalized_observation_space() -> spaces.Dict:
    """Return the exact output space for fixed_normalization."""
    bounded5 = lambda shape: spaces.Box(
        low=-NORMALIZATION_CLIP,
        high=NORMALIZATION_CLIP,
        shape=shape,
        dtype=np.float32,
    )
    bounded1 = lambda shape: spaces.Box(
        low=-1.0, high=1.0, shape=shape, dtype=np.float32
    )
    return spaces.Dict({
        "fruit_relative_position_m": bounded5((3,)),
        "fruit_relative_rotation_6d": bounded1((6,)),
        "fruit_size_estimate_m": spaces.Box(0.0, 5.0, (2,), dtype=np.float32),
        "fruit_relative_linear_velocity_estimate_m_s": bounded5((3,)),
        "fruit_relative_angular_velocity_estimate_rad_s": bounded5((3,)),
        "hand_actangle_raw": bounded1((6,)),
        "hand_target_raw": bounded1((6,)),
        "hand_tracking_error_raw": bounded1((6,)),
        "hand_speed_command": bounded1((6,)),
        "hand_force_gf": bounded5((6,)),
        "hand_force_delta_gf": bounded5((6,)),
        "hand_contact_observed": spaces.Box(0.0, 1.0, (6,), dtype=np.float32),
        "palm_twist_world": bounded5((6,)),
        "previous_action": bounded1((12,)),
        "supervisor_phase": spaces.Box(
            0.0, 1.0, (11,), dtype=np.float32
        ),
        "supervisor_phase_progress": spaces.Box(
            0.0, 1.0, (1,), dtype=np.float32
        ),
    })


class FixedObservationNormalization(gym.ObservationWrapper):
    """Stateless observation wrapper shared by PPO training and evaluation."""

    normalization_version = NORMALIZATION_VERSION

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.observation_space = normalized_observation_space()

    def observation(self, observation: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        normalized = normalize_observation(observation)
        if not self.observation_space.contains(normalized):
            raise RuntimeError("normalized observation is outside its space")
        return normalized
