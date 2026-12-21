"""Fixed-size policy observations with online estimates of fruit deformation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from hand_transfer_observation import normalize_observation, normalized_observation_space
from finger_load_distribution import five_finger_concentration
from online_mechanics_observer import (
    OnlineMechanicsObserver,
    MechanicsPrediction,
)


OBSERVER_DT_S = 0.05
FORCE_TRANSFORM_SCALE_N = 45.0
CREEP_RATE_REFERENCE_MM_S = 0.01
LOADING_RATE_REFERENCE_N_S = 4.0
OBSERVER_KEY = "mechanics_observer"
RISK_KEY = "mechanics_risk"
OBSERVATION_VERSION_94 = "mechanics_observation_94d"
OBSERVATION_VERSION_97 = "risk_observation_97d"


def normalized_force_feature(force_N: float) -> float:
    """Monotone [0,1) transform that does not saturate structurally at 45 N."""

    force = max(0.0, float(force_N))
    return force / (force + FORCE_TRANSFORM_SCALE_N)


def observer_feature_vector(
    prediction: MechanicsPrediction,
    point_irreversible_mm: float,
    conservative_irreversible_mm: float,
) -> np.ndarray:
    values = np.asarray(
        [
            normalized_force_feature(prediction.force_N),
            normalized_force_feature(prediction.conservative_force_N),
            prediction.axiality,
            point_irreversible_mm / 0.1,
            conservative_irreversible_mm / 0.1,
        ],
        dtype=np.float32,
    )
    return np.clip(
        values,
        np.zeros(5, dtype=np.float32),
        np.asarray([1.0, 1.0, 1.0, 5.0, 5.0], dtype=np.float32),
    )


class MechanicsState:
    """Observer state shared by the policy and residual controller."""

    def __init__(
        self,
        model_dir: Path,
        *,
        device: str = "auto",
        axiality_mode: str = "estimated",
        minimum_loaded_force_N: float = 1.5,
    ) -> None:
        if not np.isfinite(minimum_loaded_force_N) or minimum_loaded_force_N <= 0.0:
            raise ValueError("minimum_loaded_force_N must be finite and positive")
        self.minimum_loaded_force_N = float(minimum_loaded_force_N)
        self.observer = OnlineMechanicsObserver(
            Path(model_dir), device=device, axiality_mode=axiality_mode
        )
        self.reset()

    def reset(self) -> None:
        self.observer.reset()
        self.prediction: MechanicsPrediction | None = None
        self.risk = np.zeros(3, dtype=np.float32)
        self._previous_conservative_force_N = 0.0
        self.control_step_index = 0

    def initialize(
        self, observation: Mapping[str, np.ndarray]
    ) -> MechanicsPrediction:
        prediction = self.observer.predict(observation)
        self.prediction = prediction
        self._previous_conservative_force_N = prediction.conservative_force_N
        self.risk = np.zeros(3, dtype=np.float32)
        self.control_step_index = 0
        return prediction

    def update(
        self,
        observation: Mapping[str, np.ndarray],
        dt_s: float = OBSERVER_DT_S,
    ) -> MechanicsPrediction:
        if self.prediction is None:
            raise RuntimeError("Initialize the mechanics state before updating it")
        previous_irr = self.observer.conservative_irreversible_displacement_mm
        prediction = self.observer.update(observation, dt_s)
        current_irr = self.observer.conservative_irreversible_displacement_mm
        creep_rate = max(0.0, (current_irr - previous_irr) / dt_s)
        loading_rate = max(
            0.0,
            (prediction.conservative_force_N - self._previous_conservative_force_N)
            / dt_s,
        )
        self.risk = np.asarray(
            [
                np.clip(creep_rate / CREEP_RATE_REFERENCE_MM_S, 0.0, 1.0),
                five_finger_concentration(
                    observation,
                    minimum_loaded_force_N=self.minimum_loaded_force_N,
                ),
                np.clip(loading_rate / LOADING_RATE_REFERENCE_N_S, 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        self.prediction = prediction
        self._previous_conservative_force_N = prediction.conservative_force_N
        self.control_step_index += 1
        return prediction

    def info(self) -> dict[str, Any]:
        if self.prediction is None:
            raise RuntimeError("No mechanics prediction is available")
        return {
            "observer_version": "online_mechanics_observer",
            "force_N": float(self.prediction.force_N),
            "conservative_force_N": float(self.prediction.conservative_force_N),
            "loaded": bool(self.prediction.loaded),
            "loaded_probability": float(self.prediction.loaded_probability),
            "load_regime": self.prediction.load_regime,
            "axiality": float(self.prediction.axiality),
            "irreversible_displacement_mm": float(
                self.observer.irreversible_displacement_mm
            ),
            "conservative_irreversible_displacement_mm": float(
                self.observer.conservative_irreversible_displacement_mm
            ),
            "risk_vector": self.risk.copy(),
            "control_step_index": int(self.control_step_index),
            "force_upper_cap_N": None,
            "material_parameter_force_range_N": [5.0, 45.0],
        }


class PolicyObservationWrapper(gym.Wrapper):
    """Append the fixed 5D observer and optionally the fixed 3D risk vector."""

    def __init__(
        self,
        env: gym.Env,
        state: MechanicsState,
        *,
        include_risk: bool,
        dt_s: float = OBSERVER_DT_S,
        force_delta_factor: float = 1.0,
    ) -> None:
        super().__init__(env)
        self.state = state
        self.dt_s = dt_s
        self.force_delta_factor = force_delta_factor
        self.include_risk = bool(include_risk)
        self.observation_version = (
            OBSERVATION_VERSION_97 if self.include_risk else OBSERVATION_VERSION_94
        )
        output = dict(normalized_observation_space().spaces)
        output[OBSERVER_KEY] = spaces.Box(
            low=np.zeros(5, dtype=np.float32),
            high=np.asarray([1.0, 1.0, 1.0, 5.0, 5.0], dtype=np.float32),
            dtype=np.float32,
        )
        if self.include_risk:
            output[RISK_KEY] = spaces.Box(
                low=np.zeros(3, dtype=np.float32),
                high=np.ones(3, dtype=np.float32),
                dtype=np.float32,
            )
        self.observation_space = spaces.Dict(output)

    def _augment(
        self, observation: Mapping[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        if self.state.prediction is None:
            raise RuntimeError("Initialize the observer before requesting observations")
        result = normalize_observation(observation)
        result[OBSERVER_KEY] = observer_feature_vector(
            self.state.prediction,
            self.state.observer.irreversible_displacement_mm,
            self.state.observer.conservative_irreversible_displacement_mm,
        )
        if self.include_risk:
            result[RISK_KEY] = self.state.risk.copy()
        if not self.observation_space.contains(result):
            raise RuntimeError("Policy observation is outside its declared space")
        return result

    def _observer_input(self, observation: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Express the measured force increment over the observer's 50 ms reference interval."""
        if self.force_delta_factor == 1.0:
            return observation
        delta = observation["hand_force_delta_gf"] * np.float32(self.force_delta_factor)
        return dict(observation, hand_force_delta_gf=delta)

    def reset(self, **kwargs: Any):
        self.state.reset()
        observation, info = self.env.reset(**kwargs)
        observation = self._observer_input(observation)
        self.state.initialize(observation)
        info = dict(info)
        info[OBSERVER_KEY] = self.state.info()
        return self._augment(observation), info

    def step(self, action: np.ndarray):
        observation, reward, terminated, truncated, info = self.env.step(action)
        observation = self._observer_input(observation)
        self.state.update(observation, self.dt_s)
        info = dict(info)
        info[OBSERVER_KEY] = self.state.info()
        return self._augment(observation), reward, terminated, truncated, info


__all__ = [
    "MechanicsState",
    "PolicyObservationWrapper",
    "OBSERVATION_VERSION_94",
    "OBSERVATION_VERSION_97",
    "normalized_force_feature",
    "observer_feature_vector",
]
