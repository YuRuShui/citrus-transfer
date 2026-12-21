"""Five-hertz LMRPPO control with fixed release and continued motion after transient grasp loss."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from citrus_hand_transfer_env import HAND_CHANNELS
from citrus_transfer_env import CitrusTransferEnv
from evaluation.rules import DYNAMIC, TransferEvaluationTask
from hand_transfer_task import HandTransferPhase as Phase
from mechanics_aware_residual import MechanicsAwareResidualWrapper
from method_registry import _attenuation_config, _load_safety_config
from paper_paths import OBSERVER_MODEL_DIR, ROOT, scene_path
from policy_observation import MechanicsState, PolicyObservationWrapper
from residual_ppo_wrapper import HARD_UNLOAD_RAW, _RAW_DELTA_LIMIT
from rh56_control_core import ACTUATOR_SPECS


LOW = np.array([ACTUATOR_SPECS[k].raw_min for k in HAND_CHANNELS], dtype=np.int32)
HIGH = np.array([ACTUATOR_SPECS[k].raw_max for k in HAND_CHANNELS], dtype=np.int32)


def project_target(start, action, limits, unload):
    """Apply joint travel limits before slew limits. Forced unloading can open faster."""
    delta = np.rint(np.clip(action[:6], -1, 1) * _RAW_DELTA_LIMIT).astype(np.int32)
    before = np.clip(start + delta, LOW, HIGH)
    delta = before - start
    bypass = unload & (delta < -limits)
    target = start + np.where(bypass, delta, np.clip(delta, -limits, limits))
    return target, before, bypass


class TrainingTask(TransferEvaluationTask):
    """Track the 150 ms loss criterion without stopping a Continue episode."""

    def reset(self):
        self.entered_lift = False
        self.immediate_loss = False
        self._unstable_ticks = 0
        return super().reset()

    def _advance(self, stable, support_active, fruit_in_target, dt):
        phase = self.phase
        super()._advance(stable, support_active, fruit_in_target, dt)
        if self.phase is Phase.LIFT:
            self.entered_lift = True
        if phase in DYNAMIC and self.phase is not Phase.FAILURE:
            self._unstable_ticks = 0 if stable else self._unstable_ticks + 1
            if self._unstable_ticks * dt >= self.config.transfer_grasp_loss_confirm_s:
                self.immediate_loss = True
        if self.phase is not phase:
            self._unstable_ticks = 0


class LowFrequencyTransferEnv(CitrusTransferEnv):
    """Use the same physics and grasp criteria with 100 physics steps per decision."""

    def __init__(self, settings: dict, xml_file: str):
        super().__init__(
            xml_file=xml_file, dataset_split="train", allow_test_split=False,
            control_hz=settings["control_hz"], max_episode_seconds=settings["max_episode_seconds"],
            raw_delta_limit=_RAW_DELTA_LIMIT, speed_slew=settings["speed_slew"],
        )
        if (self.sim.dt != settings["physics_dt_s"] or self._frame_skip != settings["frame_skip"]
                or self.control_dt != settings["observer_dt_s"]):
            raise ValueError("Inconsistent physics, control and observer time steps")
        if (not np.array_equal(LOW, settings["initial_raw"])
                or not np.array_equal(HIGH, settings["upper_raw"])
                or HARD_UNLOAD_RAW != settings["unload_raw"]):
            raise ValueError("Inconsistent hand travel or unloading limits")
        self.initial_speed = settings["initial_speed"]
        self.thresholds = np.asarray(settings["observation_contact_ge_gf"])
        self.command_limits = np.asarray(settings["command_step_raw"], dtype=np.int32)
        self.release_raw_delta = settings["release_raw_delta"]
        self.release_speed_slew = settings["release_speed_slew"]
        self.unload = np.zeros(6, dtype=bool)
        bounds = json.loads((ROOT / "docs/evaluation_envelope.json").read_text(encoding="utf-8"))
        self.task_evaluator = TrainingTask(
            self.sim.model, self.task_evaluator.config, bounds["bounds_m"], settings["rule"]
        )
        self._task_state = self.task_evaluator.reset()
        self.reward_evaluator.config = replace(
            self.reward_evaluator.config, gamma=settings["reward_gamma"]
        )

    def reset(self, *, seed=None, options=None):
        if (options or {}).get("split", "train") != "train":
            raise ValueError("Fine-tuning requires synthetic training fruit")
        self.unload.fill(False)
        obs, info = super().reset(seed=seed, options=options)
        if (not np.array_equal(self._hand_target_raw, LOW) or not info["support_active"]
                or not np.all(self._hand_speed == self.initial_speed) or np.any(self._previous_action)):
            raise RuntimeError("Unexpected initial hand state or support constraint")
        return obs, info

    def _observe(self, **kwargs):
        obs = super()._observe(**kwargs)
        obs["hand_contact_observed"] = (obs["hand_force_gf"] >= self.thresholds).astype(np.float32)
        return obs

    def _apply_action(self, action):
        # The parent selects its fixed command at the start of each release cycle.
        if self._task_state.phase is not Phase.RELEASE:
            return super()._apply_action(action)
        old = self.raw_delta_limit, self.speed_slew
        self.raw_delta_limit, self.speed_slew = self.release_raw_delta, self.release_speed_slew
        try:
            super()._apply_action(action)
        finally:
            self.raw_delta_limit, self.speed_slew = old

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError("The hand command must have 12 finite components")
        phase = self._task_state.phase
        if phase is not Phase.RELEASE:
            start = self._hand_target_raw.copy()
            target, before, bypass = project_target(start, action, self.command_limits, self.unload)
            if np.any(self.unload & (target > np.maximum(LOW, start - HARD_UNLOAD_RAW))):
                raise RuntimeError("The position limit suppressed a protective unloading command")
            # Encode the accepted increment at the same scale as the 20 Hz policy.
            action = action.copy()
            action[:6] = (target - start) / _RAW_DELTA_LIMIT
        obs, reward, done, truncated, info = super().step(action)
        if self.sim.physics_step_failed or self.sim.truncated_reason is not None or not np.isfinite(reward):
            raise RuntimeError(f"Invalid physics step or reward ({self.sim.last_error})")
        if truncated and (done or self._episode_step != self.max_episode_seconds * self.control_hz):
            raise RuntimeError("Unexpected episode truncation")
        if phase is not Phase.RELEASE:
            if (not np.array_equal(self._hand_target_raw, target)
                    or not np.array_equal(self._previous_action, action)):
                raise RuntimeError("Applied command differs from the action history")
            info["rate"] = dict(start=start, target=target, before=before, bypass=bypass,
                                unload=self.unload.copy(), limited=target != before)
        info["entered_lift"] = self.task_evaluator.entered_lift
        info["immediate_loss"] = self.task_evaluator.immediate_loss
        info["task_success"] = self._task_state.phase is Phase.SUCCESS
        return obs, reward, done, truncated, info


class RateLimitedResidual(MechanicsAwareResidualWrapper):
    """Limit nominal advance and retain the full residual range for corrections."""

    def __init__(self, env, state, attenuation, settings):
        super().__init__(
            env, base_controller="FFC", mechanics_state=state, attenuation_config=attenuation,
            raw_residual_limit=settings["raw_residual_limit"],
            speed_residual_limit=settings["speed_residual_limit"],
        )
        self.nominal_limits = np.asarray(settings["nominal_step_raw"], dtype=np.int32)
        self.nominal_thresholds = np.asarray(settings["nominal_contact_ge_gf"])

    def _baseline_action(self, obs):
        contact = obs["hand_force_gf"] >= self.nominal_thresholds
        action = super()._baseline_action(dict(obs, hand_contact_observed=contact))
        remaining = HIGH - self._base_target_raw
        action[:6] *= np.minimum(self.nominal_limits, remaining) / _RAW_DELTA_LIMIT
        if np.any(action[:6]):
            current = obs["hand_target_raw"]
            _, gate = super()._apply_safety_constraints(current, current, obs)
            if gate["action"] in ("clamp", "unload"):
                action[gate["affected_channels"]] = 0
        return action

    def _apply_safety_constraints(self, desired_raw, current_raw, obs):
        result, gate = super()._apply_safety_constraints(desired_raw, current_raw, obs)
        self.env.unload.fill(False)
        if gate["action"] == "unload":
            self.env.unload[gate["affected_channels"]] = True
        return result, gate

    def step(self, action):
        before = self._base_target_raw
        obs, reward, done, truncated, info = super().step(action)
        target = self.env._hand_target_raw
        proposal = self._base_target_raw
        if np.any((proposal < before) | (proposal > before + self.nominal_limits) | (proposal > HIGH)):
            raise RuntimeError("Nominal trajectory exceeded its position or increment bounds")
        # Limit the lead to one residual range. Unloading also rolls back the nominal path.
        lead = np.where(self.env.unload, 0, self._raw_residual_limit)
        self._base_target_raw = np.minimum(proposal, target + lead).astype(np.float32)
        info["residual_final_action"] = self.env._previous_action.copy()
        if "rate" in info:
            info["rate"].update(nominal=proposal.copy(), nominal_before=before.copy(),
                                nominal_next=self._base_target_raw.copy())
        return obs, reward, done, truncated, info


def make_low_frequency_env(
    config: dict, *, mesh_dir: Path | None = None, observer_model_dir: Path | None = None,
    observer_device: str = "auto",
) -> gym.Env:
    """Construct the 5 Hz training environment using the shared mechanics observer."""
    settings = config["environment"]
    safety = _load_safety_config()
    state = MechanicsState(
        Path(observer_model_dir or OBSERVER_MODEL_DIR), device=observer_device,
        minimum_loaded_force_N=safety["reward"]["minimum_loaded_force_N"],
    )
    with scene_path(mesh_dir) as xml:
        raw = LowFrequencyTransferEnv(settings, str(xml))
    try:
        residual = RateLimitedResidual(raw, state, _attenuation_config(safety), settings)
        return PolicyObservationWrapper(
            residual, state, include_risk=True, dt_s=settings["observer_dt_s"],
            force_delta_factor=settings["force_delta_factor"],
        )
    except Exception:
        raw.close()
        raise
