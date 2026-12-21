"""Attenuate positive position and speed residuals according to mechanical risk. Apply the hand safety constraints before execution."""

from __future__ import annotations

from value_records import immutable_record
from typing import Any

import gymnasium as gym
import numpy as np

from residual_ppo_wrapper import (
    HARD_UNLOAD_RAW,
    _FINGER_FORCE_THRESHOLD_N,
    _HARD_UTILIZATION,
    _THUMB_FORCE_THRESHOLD_N,
    _UTILIZATION_EPS,
    _WARNING_UTILIZATION,
    _RAW_DELTA_LIMIT,
    ResidualActionWrapper,
)
from finger_load_distribution import five_finger_force_shares
from policy_observation import MechanicsState


MR_EXECUTION_PROFILE = "mechanics_aware_residual"


@immutable_record
class MechanicsRiskAttenuationConfig:
    soft_creep_rate_gain: float
    soft_loading_rate_gain: float
    soft_concentration_gain: float
    minimum_global_positive_gain: float
    minimum_channel_concentration_gain: float

    def __post_init__(self) -> None:
        for name, value in {
            "soft_creep_rate_gain": self.soft_creep_rate_gain,
            "soft_loading_rate_gain": self.soft_loading_rate_gain,
            "soft_concentration_gain": self.soft_concentration_gain,
            "minimum_global_positive_gain": self.minimum_global_positive_gain,
            "minimum_channel_concentration_gain": self.minimum_channel_concentration_gain,
        }.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if self.minimum_global_positive_gain <= 0.0:
            raise ValueError(
                f"minimum_global_positive_gain must be > 0, got {self.minimum_global_positive_gain}"
            )
        if self.minimum_channel_concentration_gain <= 0.0:
            raise ValueError(
                f"minimum_channel_concentration_gain must be > 0, got {self.minimum_channel_concentration_gain}"
            )


def residual_safety_config(config: MechanicsRiskAttenuationConfig | None = None) -> dict[str, object]:
    if config is None:
        config = MechanicsRiskAttenuationConfig(
            soft_creep_rate_gain=0.25,
            soft_loading_rate_gain=0.25,
            soft_concentration_gain=0.25,
            minimum_global_positive_gain=0.5,
            minimum_channel_concentration_gain=0.75,
        )
    return {
        "wrapper_version": MR_EXECUTION_PROFILE,
        "risk_semantics": "continuous_positive_residual_attenuation",
        "absolute_irreversible_limit_mm": None,
        "irreversible_threshold_semantics": "none",
        "hardware_warning_utilization": _WARNING_UTILIZATION,
        "hardware_hard_utilization": _HARD_UTILIZATION,
        "raw_delta_limit": _RAW_DELTA_LIMIT,
        "soft_creep_rate_gain": config.soft_creep_rate_gain,
        "soft_loading_rate_gain": config.soft_loading_rate_gain,
        "soft_concentration_gain": config.soft_concentration_gain,
        "minimum_global_positive_gain": config.minimum_global_positive_gain,
        "minimum_channel_concentration_gain": config.minimum_channel_concentration_gain,
        "positive_speed_residual_attenuation": True,
        "speed_residual_units": "RH56_setspeed_command",
        "contact_hold_during_transfer": True,
    }


class MechanicsAwareResidualWrapper(ResidualActionWrapper):
    """Apply continuous mechanics risk attenuation before hardware safety constraints."""

    def __init__(
        self,
        env: gym.Env,
        base_controller: str,
        mechanics_state: MechanicsState,
        attenuation_config: MechanicsRiskAttenuationConfig | None = None,
        raw_residual_limit: float = 40.0,
        speed_residual_limit: float = 100.0,
    ) -> None:
        super().__init__(
            env,
            base_controller=base_controller,
            raw_residual_limit=raw_residual_limit,
            speed_residual_limit=speed_residual_limit,
        )
        self.mechanics_state = mechanics_state
        self._attenuation_config = attenuation_config or MechanicsRiskAttenuationConfig(
            soft_creep_rate_gain=0.25,
            soft_loading_rate_gain=0.25,
            soft_concentration_gain=0.25,
            minimum_global_positive_gain=0.5,
            minimum_channel_concentration_gain=0.75,
        )

    def _risk_gains(
        self,
        obs: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, float, np.ndarray]:
        risk = np.asarray(self.mechanics_state.risk, dtype=np.float64)
        if risk.shape != (3,) or not np.all(np.isfinite(risk)):
            raise RuntimeError("Mechanical risk state is invalid")
        creep_rate, concentration, loading_rate = np.clip(risk, 0.0, 1.0)
        cfg = self._attenuation_config
        global_gain = float(
            np.clip(
                1.0 - cfg.soft_creep_rate_gain * creep_rate - cfg.soft_loading_rate_gain * loading_rate,
                cfg.minimum_global_positive_gain,
                1.0,
            )
        )
        shares = five_finger_force_shares(obs)
        max_share = float(np.max(shares)) if shares.size else 0.0
        channel_gain = np.ones(6, dtype=np.float64) * global_gain
        if max_share > 0.0:
            grouped_gain = np.clip(
                1.0 - cfg.soft_concentration_gain * concentration * shares / max_share,
                cfg.minimum_channel_concentration_gain,
                1.0,
            )
            channel_gain[:4] *= grouped_gain[:4]
            channel_gain[4:] *= grouped_gain[4]
        return risk, global_gain, channel_gain

    def _attenuate_speed_residual(
        self,
        action: np.ndarray,
        obs: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        adjusted = np.asarray(action, dtype=np.float32).copy()
        risk, global_gain, channel_gain = self._risk_gains(obs)
        requested_offset = adjusted[6:].astype(np.float64) * self._speed_residual_limit
        positive = requested_offset > 0.0
        applied_offset = requested_offset.copy()
        applied_offset[positive] *= channel_gain[positive]
        adjusted[6:] = np.clip(
            applied_offset / self._speed_residual_limit,
            -1.0,
            1.0,
        ).astype(np.float32)
        return adjusted, {
            "risk_vector": risk.astype(np.float32),
            "global_positive_residual_gain": global_gain,
            "channel_positive_residual_gain": channel_gain.astype(np.float32),
            "speed_attenuation_triggered": bool(np.any(positive & (channel_gain < 1.0))),
            "speed_offset_requested": requested_offset.astype(np.float32),
            "speed_offset_applied": applied_offset.astype(np.float32),
        }

    def step(self, action: np.ndarray):
        original = np.asarray(action, dtype=np.float32)
        if original.shape != (12,) or not np.all(np.isfinite(original)):
            raise ValueError("residual action must be a finite array of shape (12,)")
        original = np.clip(original, -1.0, 1.0)
        obs = self._last_obs
        if obs is None:
            raise RuntimeError("step() called before reset()")
        adjusted, speed_info = self._attenuate_speed_residual(original, obs)
        next_obs, reward, terminated, truncated, info = super().step(adjusted)
        info = dict(info)
        info["residual_ppo_output"] = original.copy()
        info["residual_ppo_output_after_soft_risk"] = adjusted.copy()
        info["residual_speed_offset_requested"] = speed_info["speed_offset_requested"]
        info["residual_speed_offset_applied"] = speed_info["speed_offset_applied"]
        constraint = dict(info.get("residual_safety_constraint", {}))
        constraint.update(speed_info)
        info["residual_safety_constraint"] = constraint
        return next_obs, reward, terminated, truncated, info

    def _apply_safety_constraints(
        self,
        desired_raw: np.ndarray,
        current_raw: np.ndarray,
        obs: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if self._base_target_raw is None:
            raise RuntimeError("base position target is unavailable before reset")

        risk, global_gain, channel_gain = self._risk_gains(obs)

        residual = np.asarray(desired_raw, dtype=np.float64) - self._base_target_raw
        positive = residual > 0.0
        residual[positive] *= channel_gain[positive]
        desired_raw = np.clip(self._base_target_raw + residual, 0.0, 1000.0)

        constraint_info: dict[str, Any] = {
            "triggered": False,
            "action": "none",
            "reason": "",
            "force_utilization_max": 0.0,
            "force_rate_N_s_max": 0.0,
            "contact_loss": False,
            "affected_channels": [],
            "risk_vector": risk.astype(np.float32),
            "global_positive_residual_gain": global_gain,
            "channel_positive_residual_gain": channel_gain.astype(np.float32),
            "absolute_irreversible_limit_mm": None,
        }

        force_gf = np.asarray(obs["hand_force_gf"], dtype=np.float64)
        threshold_gf = np.asarray(
            [_FINGER_FORCE_THRESHOLD_N] * 4 + [_THUMB_FORCE_THRESHOLD_N] * 2,
            dtype=np.float64,
        ) / 0.00980665
        utilization = np.abs(force_gf) / threshold_gf
        max_util = float(np.max(utilization))
        constraint_info["force_utilization_max"] = max_util

        if max_util >= _HARD_UTILIZATION - _UTILIZATION_EPS:
            constraint_info["triggered"] = True
            constraint_info["action"] = "unload"
            constraint_info["reason"] = f"force_utilization={max_util:.3f} >= 1.0"
            for index in range(6):
                if utilization[index] >= _HARD_UTILIZATION - _UTILIZATION_EPS:
                    desired_raw[index] = min(
                        desired_raw[index], current_raw[index] - HARD_UNLOAD_RAW
                    )
                    constraint_info["affected_channels"].append(index)
            return desired_raw, constraint_info

        if max_util >= _WARNING_UTILIZATION - _UTILIZATION_EPS:
            constraint_info["triggered"] = True
            constraint_info["action"] = "clamp"
            constraint_info["reason"] = f"force_utilization={max_util:.3f} >= 0.8"
            for index in range(6):
                if utilization[index] >= _WARNING_UTILIZATION - _UTILIZATION_EPS:
                    desired_raw[index] = min(desired_raw[index], current_raw[index])
                    constraint_info["affected_channels"].append(index)
            return desired_raw, constraint_info

        onehot = np.asarray(obs["supervisor_phase"], dtype=np.float32)
        phase_index = int(np.argmax(onehot))
        if 4 <= phase_index <= 6:
            contact = np.asarray(obs["hand_contact_observed"], dtype=np.float32) > 0.5
            if np.any(~contact):
                constraint_info["triggered"] = True
                constraint_info["action"] = "contact_hold"
                constraint_info["reason"] = "contact loss during transfer"
                constraint_info["contact_loss"] = True
                for index in range(6):
                    if not contact[index]:
                        desired_raw[index] = max(desired_raw[index], current_raw[index])
                        constraint_info["affected_channels"].append(index)
        return desired_raw, constraint_info
