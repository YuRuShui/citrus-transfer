"""Apply bounded position and speed residuals to the base controller commands, then enforce the hand safety constraints."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

import hand_transfer_baselines

# Channel order: little, ring, middle, index, thumb_flex, thumb_abd
# Force thresholds: 4 fingers 10 N, thumb 15 N
_FINGER_FORCE_THRESHOLD_N = 10.0
_THUMB_FORCE_THRESHOLD_N = 15.0
_WARNING_UTILIZATION = 0.8
_HARD_UTILIZATION = 1.0
_UTILIZATION_EPS = 1e-6
_FORCE_RATE_LIMIT_N_S = 4.0
_RAW_DELTA_LIMIT = 40.0
_SPEED_MIN = 50.0
_SPEED_MAX = 1000.0
RESIDUAL_WRAPPER_VERSION = "ordinary_residual"
HARD_UNLOAD_RAW = 20.0


def _normalized_speed(speed: float) -> float:
    return float(np.clip((2.0 * speed - 1050.0) / 950.0, -1.0, 1.0))


def _is_grasp_phase(obs: dict[str, np.ndarray]) -> bool:
    onehot = obs["supervisor_phase"]
    phase_idx = int(np.argmax(onehot))
    return phase_idx <= 7  # PREGRASP through RELEASE


def _is_transfer_phase(obs: dict[str, np.ndarray]) -> bool:
    onehot = obs["supervisor_phase"]
    phase_idx = int(np.argmax(onehot))
    return 4 <= phase_idx <= 6  # LIFT, TRANSFER, HOVER


def safety_config() -> dict[str, object]:
    """Return the fixed safety constraint contract for run_config.json."""
    return {
        "wrapper_version": RESIDUAL_WRAPPER_VERSION,
        "raw_delta_limit": _RAW_DELTA_LIMIT,
        "hard_unload_raw": HARD_UNLOAD_RAW,
        "finger_force_threshold_N": _FINGER_FORCE_THRESHOLD_N,
        "thumb_force_threshold_N": _THUMB_FORCE_THRESHOLD_N,
        "warning_utilization": _WARNING_UTILIZATION,
        "hard_utilization": _HARD_UTILIZATION,
        "force_rate_limit_N_s": _FORCE_RATE_LIMIT_N_S,
    }


class ResidualActionWrapper(gym.Wrapper):
    """Residual PPO wrapper with bounded target offset and safety constraints.

    Parameters
    ----------
    env : gym.Env
        The base CitrusTransferBase environment.
    base_controller : str
        One of ``"FFC"`` or ``"fixed_close"``.
    raw_residual_limit : float
        Max absolute offset from the base position target, in raw units.
    speed_residual_limit : float
        Max absolute offset from the base speed in RH56 ``setspeed``
        command units.  This is not a Cartesian speed in mm/s.
    """

    def __init__(
        self,
        env: gym.Env,
        base_controller: str,
        raw_residual_limit: float = 40.0,
        speed_residual_limit: float = 100.0,
    ) -> None:
        super().__init__(env)
        if base_controller not in ("fixed_close", "FFC"):
            raise ValueError(
                f"base_controller must be 'fixed_close' or 'FFC', "
                f"got {base_controller!r}"
            )
        if not np.isfinite(raw_residual_limit) or raw_residual_limit <= 0.0:
            raise ValueError("raw_residual_limit must be finite and positive")
        if not np.isfinite(speed_residual_limit) or speed_residual_limit <= 0.0:
            raise ValueError("speed_residual_limit must be finite and positive")
        self._base_controller = base_controller
        self._raw_residual_limit = float(raw_residual_limit)
        self._speed_residual_limit = float(speed_residual_limit)
        self._step = 0
        self._last_obs: dict[str, np.ndarray] | None = None
        self._base_target_raw: np.ndarray | None = None
        self._prev_force_gf: np.ndarray | None = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        self._step = 0
        self._prev_force_gf = None

        obs, info = self.env.reset(seed=seed, options=options)
        self._last_obs = obs
        self._base_target_raw = np.asarray(
            obs["hand_target_raw"], dtype=np.float32
        )
        return obs, info

    def _baseline_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return hand_transfer_baselines.baseline_action(obs, self._step, self._base_controller)

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        obs = self._last_obs
        if obs is None:
            raise RuntimeError("step() called before reset()")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (12,) or not np.all(np.isfinite(action)):
            raise ValueError("residual action must be a finite array of shape (12,)")
        action = np.clip(action, -1.0, 1.0)

        # ---- 1. Nominal baseline action ----
        base = self._baseline_action(obs)

        # ---- 2. Update base position target trajectory ----
        baseline_delta = np.asarray(base[:6], dtype=np.float32) * _RAW_DELTA_LIMIT
        self._base_target_raw = np.clip(
            self._base_target_raw + baseline_delta, 0.0, 1000.0,
        )

        # ---- 3. PPO residual: bounded absolute offset to base position target ----
        raw_offset = np.asarray(action[:6], dtype=np.float32) * self._raw_residual_limit
        speed_offset = np.asarray(action[6:], dtype=np.float32) * self._speed_residual_limit

        # ---- 4. Desired target = base + bounded offset ----
        desired_raw = np.clip(
            self._base_target_raw + raw_offset, 0.0, 1000.0,
        )

        # ---- 5. Safety constraints constrain the final target ----
        current_raw = np.asarray(obs["hand_target_raw"], dtype=np.float32)
        desired_raw, constraint_info = self._apply_safety_constraints(
            desired_raw, current_raw, obs
        )

        # ---- 6. Convert to env action space ----
        base_target_from_current = np.clip(
            current_raw + baseline_delta, 0.0, 1000.0
        )
        if np.allclose(desired_raw, base_target_from_current):
            # Preserve the baseline action at raw boundaries so the
            # previous_action observation is also identical under zero residual.
            env_action_raw = np.asarray(base[:6], dtype=np.float32)
        else:
            raw_delta = np.clip(
                desired_raw - current_raw, -_RAW_DELTA_LIMIT, _RAW_DELTA_LIMIT
            )
            env_action_raw = np.clip(
                raw_delta / _RAW_DELTA_LIMIT, -1.0, 1.0
            )

        # Speed: base 350 + bounded absolute offset
        base_speed_mapped = np.full(6, _normalized_speed(350.0), dtype=np.float32)
        env_action_speed = np.clip(
            base_speed_mapped + speed_offset / (_SPEED_MAX - _SPEED_MIN) * 2.0,
            -1.0, 1.0,
        )

        final_action = np.concatenate([env_action_raw, env_action_speed]).astype(np.float32)

        self._step += 1
        next_obs, reward, terminated, truncated, info = self.env.step(final_action)

        info["residual_base_action"] = base
        info["residual_final_action"] = final_action
        info["residual_ppo_output"] = np.asarray(action, dtype=np.float32)
        info["residual_base_target_raw"] = self._base_target_raw.copy()
        info["residual_raw_offset"] = desired_raw - self._base_target_raw
        info["residual_safety_constraint"] = constraint_info

        self._last_obs = next_obs
        return next_obs, reward, terminated, truncated, info

    def _apply_safety_constraints(
        self,
        desired_raw: np.ndarray,
        current_raw: np.ndarray,
        obs: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Constrain the final raw target using deployable observations."""
        constraint_info: dict[str, Any] = {
            "triggered": False,
            "action": "none",
            "reason": "",
            "force_utilization_max": 0.0,
            "force_rate_N_s_max": 0.0,
            "contact_loss": False,
            "affected_channels": [],
        }

        force_gf = np.asarray(obs["hand_force_gf"], dtype=np.float64)
        prev_force_gf = self._prev_force_gf
        self._prev_force_gf = force_gf.copy()

        # Per-channel force thresholds (gf): 4 fingers 10N, thumb 15N
        force_threshold_gf = np.array(
            [_FINGER_FORCE_THRESHOLD_N] * 4
            + [_THUMB_FORCE_THRESHOLD_N] * 2,
            dtype=np.float64,
        ) / 0.00980665

        force_utilization = np.abs(force_gf) / force_threshold_gf
        max_util = float(np.max(force_utilization))
        constraint_info["force_utilization_max"] = max_util

        # --- Gate A: Hard force limit → active unload ---
        if max_util >= _HARD_UTILIZATION - _UTILIZATION_EPS:
            constraint_info["triggered"] = True
            constraint_info["action"] = "unload"
            constraint_info["reason"] = (
                f"force_utilization={max_util:.3f} >= 1.0"
            )
            for i in range(6):
                if force_utilization[i] >= _HARD_UTILIZATION - _UTILIZATION_EPS:
                    desired_raw[i] = min(
                        desired_raw[i], current_raw[i] - HARD_UNLOAD_RAW
                    )
                    constraint_info["affected_channels"].append(i)
            return desired_raw, constraint_info

        # --- Gate B: Warning → stop closing only the affected channels ---
        if max_util >= _WARNING_UTILIZATION - _UTILIZATION_EPS:
            constraint_info["triggered"] = True
            constraint_info["action"] = "clamp"
            constraint_info["reason"] = (
                f"force_utilization={max_util:.3f} >= 0.8"
            )
            for i in range(6):
                if force_utilization[i] >= _WARNING_UTILIZATION - _UTILIZATION_EPS:
                    desired_raw[i] = min(desired_raw[i], current_raw[i])
                    constraint_info["affected_channels"].append(i)
            return desired_raw, constraint_info

        # --- Gate C: Force rate limit ---
        if prev_force_gf is not None:
            force_gf_abs = np.abs(force_gf)
            prev_force_gf_abs = np.abs(prev_force_gf)
            force_rate = (force_gf_abs - prev_force_gf_abs) / self.env.unwrapped.control_dt
            force_rate_N_s = force_rate * 0.00980665
            max_rate = float(np.max(force_rate_N_s))
            constraint_info["force_rate_N_s_max"] = max_rate
            if max_rate > _FORCE_RATE_LIMIT_N_S:
                constraint_info["triggered"] = True
                constraint_info["action"] = "rate_limit"
                constraint_info["reason"] = (
                    f"force_rate={max_rate:.3f} N/s > 4.0"
                )
                for i in range(6):
                    if force_rate_N_s[i] > _FORCE_RATE_LIMIT_N_S:
                        desired_raw[i] = min(desired_raw[i], current_raw[i])
                        constraint_info["affected_channels"].append(i)
                return desired_raw, constraint_info

        # --- Gate D: Contact loss during transfer → forbid opening ---
        if _is_transfer_phase(obs):
            contact = np.asarray(obs["hand_contact_observed"], dtype=np.float32) > 0.5
            if np.any(~contact):
                constraint_info["triggered"] = True
                constraint_info["action"] = "contact_hold"
                constraint_info["reason"] = "contact loss during transfer"
                constraint_info["contact_loss"] = True
                for i in range(6):
                    if not contact[i]:
                        desired_raw[i] = max(desired_raw[i], current_raw[i])
                        constraint_info["affected_channels"].append(i)
                return desired_raw, constraint_info

        return desired_raw, constraint_info
