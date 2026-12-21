"""Hand-only Gymnasium environment for RH56 citrus transfer.

The policy sees only the low-dimensional hand interface.  RM63 follows the
environment's fixed transfer supervisor.  MuJoCo contact, physical
mass/friction and damage state stay out of the policy observation and are
available only through ``info``.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

import rh56_control_core as core
from fruit_contact_analysis import FruitContactAnalyzer
from fruit_virtual_mechanics import FruitVirtualMechanics
from hand_transfer_randomization import HandTransferDomainRandomizer
from hand_transfer_reward import HandTransferRewardConfig, HandTransferRewardEvaluator
from hand_transfer_task import (
    HandTransferPhase,
    HandTransferTaskEvaluator,
)
from rh56_force_limiter import RH56ForceLimiter
from rh56_runtime import RobotSimulation, RuntimeConfig
from rm63_cartesian_control import RM63EndEffectorPoseController
from rm63_cartesian_control import rotation_matrix_to_rpy_zyx


ENV_ID = "CitrusTransferBase"
HAND_CHANNELS = tuple(core.SETANGLE1_ORDER)
PHASE_NAMES = (
    "PREGRASP",
    "SUPPORTED_GRASP_VERIFICATION",
    "SUPPORT_REMOVAL",
    "UNSUPPORTED_GRASP_VERIFICATION",
    "LIFT",
    "TRANSFER",
    "HOVER",
    "RELEASE",
    "SETTLE",
    "SUCCESS",
    "FAILURE",
)


def _register() -> None:
    """Register idempotently so importing this module is safe in test suites."""

    if ENV_ID not in gym.envs.registration.registry:
        gym.register(
            id=ENV_ID,
            entry_point="citrus_hand_transfer_env:CitrusHandTransferEnv",
            max_episode_steps=None,
        )


def _rotation_6d(rotation: np.ndarray) -> np.ndarray:
    return np.asarray(rotation[:, :2], dtype=np.float64).reshape(6)


def _rotation_increment(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Return a finite small-angle estimate without relying on true velocity."""

    delta = previous.T @ current
    skew = 0.5 * np.asarray(
        (delta[2, 1] - delta[1, 2],
         delta[0, 2] - delta[2, 0],
         delta[1, 0] - delta[0, 1]),
        dtype=np.float64,
    )
    trace = float(np.clip((np.trace(delta) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(trace))
    sinc = float(np.sin(angle))
    if angle < 1e-8:
        return skew
    if abs(sinc) < 1e-7:
        # This branch is only a bounded fallback for a near-pi estimate.
        return skew
    return skew * (angle / sinc)


class CitrusHandTransferEnv(gym.Env[dict[str, np.ndarray], np.ndarray]):
    """Five-finger RH56 hand-only interface with a fixed RM63 base."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        xml_file: str = "scene.xml",
        control_hz: float = 20.0,
        max_episode_seconds: float = 20.0,
        raw_delta_limit: float = 40.0,
        speed_min: int = 50,
        speed_max: int = 1000,
        speed_slew: int = 100,
        randomization_enabled: bool = True,
        damage_lambda: float = 1.0,
        dataset_split: str | None = None,
    ) -> None:
        super().__init__()
        if not np.isfinite(control_hz) or control_hz <= 0.0:
            raise ValueError("control_hz must be positive and finite")
        if not np.isfinite(max_episode_seconds) or max_episode_seconds <= 0.0:
            raise ValueError("max_episode_seconds must be positive and finite")
        if not np.isfinite(raw_delta_limit) or raw_delta_limit <= 0.0:
            raise ValueError("raw_delta_limit must be positive and finite")
        if not 0 <= speed_min <= speed_max <= 1000:
            raise ValueError("speed range must be within [0,1000]")
        if speed_slew <= 0:
            raise ValueError("speed_slew must be positive")
        if dataset_split not in (None, "", "train", "validation", "test"):
            raise ValueError(
                f"dataset_split must be None, '', 'train', 'validation', "
                f"or 'test', got {dataset_split!r}"
            )
        self._dataset_split = dataset_split

        self.control_hz = float(control_hz)
        self.control_dt = 1.0 / self.control_hz
        self.max_episode_seconds = float(max_episode_seconds)
        self.raw_delta_limit = float(raw_delta_limit)
        self.speed_min = int(speed_min)
        self.speed_max = int(speed_max)
        self.speed_slew = int(speed_slew)
        self._frame_skip: int | None = None
        self._episode_step = 0
        self._previous_action = np.zeros(12, dtype=np.float32)
        self._phase_index = 0

        self.sim = RobotSimulation(
            RuntimeConfig(
                xml_file=xml_file,
                max_total_sim_time_s=self.max_episode_seconds + 1.0,
            )
        )
        self.randomizer = HandTransferDomainRandomizer(
            self.sim.model,
            config=None,
        )
        self.randomizer.config = type(self.randomizer.config)(
            enabled=bool(randomization_enabled),
            friction_scale_range=self.randomizer.config.friction_scale_range,
        )
        self.force_limiter = RH56ForceLimiter(self.sim.hand.controllers)
        self.contact_analyzer = FruitContactAnalyzer(self.sim.model)
        self.virtual_mechanics = FruitVirtualMechanics()
        self.task_evaluator = HandTransferTaskEvaluator(self.sim.model)
        self._damage_lambda = float(damage_lambda)
        self.reward_evaluator = HandTransferRewardEvaluator(
            HandTransferRewardConfig(damage_lambda=self._damage_lambda)
        )

        model = self.sim.model
        self._fruit_body_id = self._require(mujoco.mjtObj.mjOBJ_BODY, "orange")
        self._fruit_joint_id = self._require(
            mujoco.mjtObj.mjOBJ_JOINT, "orange_free"
        )
        self._fruit_qpos_adr = int(model.jnt_qposadr[self._fruit_joint_id])
        self._fruit_dof_adr = int(model.jnt_dofadr[self._fruit_joint_id])
        self._anchor_body_id = self._require(
            mujoco.mjtObj.mjOBJ_BODY, "fruit_support_anchor"
        )
        self._anchor_mocap_id = int(model.body_mocapid[self._anchor_body_id])
        if self._anchor_mocap_id < 0:
            raise ValueError("fruit_support_anchor must be a mocap body")
        self._support_eq_id = self._require(
            mujoco.mjtObj.mjOBJ_EQUALITY, "fruit_initial_support"
        )
        self._grasp_site_id = self._require(
            mujoco.mjtObj.mjOBJ_SITE, "RH56_grasp_reference"
        )
        self._palm_body_id = self._require(
            mujoco.mjtObj.mjOBJ_BODY, "RH56_hand"
        )
        self._palm_support_geom_id = self._require(
            mujoco.mjtObj.mjOBJ_GEOM, "RH56_palm_up_collision"
        )
        self._palm_up_joint_targets: tuple[float, ...] | None = None
        self._arm_reset_target = dict(self.sim.arm.target_rad)
        self._hand_target_raw = np.zeros(6, dtype=np.int32)
        self._hand_speed = np.full(6, 550, dtype=np.int32)
        self._previous_force_gf = np.zeros(6, dtype=np.float64)
        self._previous_relative_position = np.zeros(3, dtype=np.float64)
        self._previous_relative_rotation = np.eye(3, dtype=np.float64)
        self._relative_linear_velocity = np.zeros(3, dtype=np.float64)
        self._relative_angular_velocity = np.zeros(3, dtype=np.float64)
        self._last_randomization = self.randomizer.sample
        self._contact = self.contact_analyzer.analyze(self.sim.data)
        self._mechanics = self.virtual_mechanics.snapshot
        self._task_state = self.task_evaluator.reset()
        self._supervisor_targets: dict[HandTransferPhase, dict[str, float]] = {}
        self._supervisor_plan_valid = False
        self._supervisor_plan_error = "not_planned"
        self._release_flip_duration_s = 2.0
        self._release_mid_target = dict(self._arm_reset_target)
        self._supervisor_start_target = dict(self._arm_reset_target)
        self._supervisor_destination = dict(self._arm_reset_target)
        self._supervisor_active_phase = HandTransferPhase.PREGRASP
        # Transfer disturbance configuration
        self._transfer_disturbance_amp_rad = 0.0
        self._transfer_disturbance_freq_hz = 0.0
        self._transfer_disturbance_start_time = 0.0

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(12,), dtype=np.float32
        )
        self.observation_space = spaces.Dict({
            "fruit_relative_position_m": spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32),
            "fruit_relative_rotation_6d": spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32),
            "fruit_size_estimate_m": spaces.Box(0.0, np.inf, (2,), dtype=np.float32),
            "fruit_relative_linear_velocity_estimate_m_s": spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32),
            "fruit_relative_angular_velocity_estimate_rad_s": spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32),
            "hand_actangle_raw": spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32),
            "hand_target_raw": spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32),
            "hand_tracking_error_raw": spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32),
            "hand_speed_command": spaces.Box(float(speed_min), float(speed_max), (6,), dtype=np.float32),
            "hand_force_gf": spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32),
            "hand_force_delta_gf": spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32),
            "hand_contact_observed": spaces.Box(0.0, 1.0, (6,), dtype=np.float32),
            "palm_twist_world": spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32),
            "previous_action": spaces.Box(-1.0, 1.0, (12,), dtype=np.float32),
            "supervisor_phase": spaces.Box(0.0, 1.0, (len(PHASE_NAMES),), dtype=np.float32),
            "supervisor_phase_progress": spaces.Box(0.0, 1.0, (1,), dtype=np.float32),
        })
        self._frame_skip = self._compute_frame_skip()

    def _require(self, object_type: mujoco.mjtObj, name: str) -> int:
        object_id = int(mujoco.mj_name2id(self.sim.model, object_type, name))
        if object_id < 0:
            raise ValueError(f"missing MuJoCo object: {name}")
        return object_id

    def _compute_frame_skip(self) -> int:
        ratio = self.control_dt / self.sim.dt
        frame_skip = int(round(ratio))
        if frame_skip <= 0 or not np.isclose(ratio, frame_skip, rtol=0.0, atol=1e-10):
            raise ValueError(
                f"control_hz={self.control_hz} does not align with MuJoCo dt={self.sim.dt}"
            )
        return frame_skip

    def _sync_fruit_and_support(self, quaternion_wxyz: tuple[float, ...]) -> None:
        data = self.sim.data
        site_position = np.asarray(data.site_xpos[self._grasp_site_id], dtype=np.float64)
        qpos = self._fruit_qpos_adr
        data.qpos[qpos : qpos + 3] = site_position
        data.qpos[qpos + 3 : qpos + 7] = np.asarray(quaternion_wxyz, dtype=np.float64)
        data.qvel[self._fruit_dof_adr : self._fruit_dof_adr + 6] = 0.0
        data.mocap_pos[self._anchor_mocap_id] = site_position
        data.mocap_quat[self._anchor_mocap_id] = np.asarray(quaternion_wxyz, dtype=np.float64)
        data.eq_active[self._support_eq_id] = 1
        mujoco.mj_forward(self.sim.model, data)

    def _initialize_palm_up_pregrasp(self) -> None:
        """Set the new environment's reset pose with palm normal at world +Z."""

        model = self.sim.model
        data = self.sim.data
        pose_controller = RM63EndEffectorPoseController(
            model, data, self.sim.arm
        )
        position_base, _ = pose_controller.current_pose()
        palm_rotation_world = np.asarray(
            data.geom_xmat[self._palm_support_geom_id], dtype=np.float64
        ).reshape(3, 3)
        normal_world = palm_rotation_world[:, 2]
        desired_normal = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
        cross = np.cross(normal_world, desired_normal)
        cosine = float(np.clip(np.dot(normal_world, desired_normal), -1.0, 1.0))
        if cosine <= -1.0 + 1e-10:
            raise RuntimeError("palm normal is antiparallel; reset rotation is ambiguous")
        skew = np.asarray(
            ((0.0, -cross[2], cross[1]),
             (cross[2], 0.0, -cross[0]),
             (-cross[1], cross[0], 0.0)),
            dtype=np.float64,
        )
        align_world = np.eye(3) + skew + skew @ skew / (1.0 + cosine)
        link6_id = self._require(mujoco.mjtObj.mjOBJ_BODY, "rm_63_b_Link6")
        base_id = self._require(mujoco.mjtObj.mjOBJ_BODY, "rm_63_b_base")
        current_link_world = np.asarray(
            data.xmat[link6_id], dtype=np.float64
        ).reshape(3, 3)
        world_to_base = np.asarray(
            data.xmat[base_id], dtype=np.float64
        ).reshape(3, 3).T
        if self._palm_up_joint_targets is None:
            grasp_local_link = current_link_world.T @ (
                np.asarray(data.site_xpos[self._grasp_site_id])
                - np.asarray(data.xpos[link6_id])
            )
            target_id = self._require(
                mujoco.mjtObj.mjOBJ_SITE, "target_box_center"
            )
            desired_fruit_world = (
                np.asarray(data.site_xpos[target_id], dtype=np.float64)
                + np.asarray((0.0, 0.0, 0.10))
            )
            lift_delta_base = world_to_base @ np.asarray((0.0, 0.0, 0.08))
            best: tuple[float, tuple[float, ...]] | None = None
            # Palm-up leaves yaw free. Search deterministic candidates and
            # select a branch that remains continuous through all keyframes.
            for yaw in np.linspace(-np.pi, np.pi, 25):
                cosine_yaw, sine_yaw = np.cos(yaw), np.sin(yaw)
                yaw_world = np.asarray(
                    ((cosine_yaw, -sine_yaw, 0.0),
                     (sine_yaw, cosine_yaw, 0.0),
                     (0.0, 0.0, 1.0)),
                    dtype=np.float64,
                )
                desired_link_world = yaw_world @ align_world @ current_link_world
                desired_rpy_base = rotation_matrix_to_rpy_zyx(
                    world_to_base @ desired_link_world
                )
                initial = pose_controller.solve_pose(
                    position_base, desired_rpy_base
                )
                if not initial.converged:
                    continue
                fruit_world = (
                    np.asarray(data.xpos[link6_id], dtype=np.float64)
                    + desired_link_world @ grasp_local_link
                )
                hover_delta_base = world_to_base @ (
                    desired_fruit_world - fruit_world
                )
                lift = pose_controller.solve_pose(
                    position_base + lift_delta_base,
                    desired_rpy_base,
                    seed_joint_rad=initial.joint_targets_rad,
                )
                transfer = pose_controller.solve_pose(
                    position_base
                    + 0.5 * (hover_delta_base + lift_delta_base),
                    desired_rpy_base,
                    seed_joint_rad=(
                        lift.joint_targets_rad if lift.converged else None
                    ),
                )
                hover = pose_controller.solve_pose(
                    position_base + hover_delta_base,
                    desired_rpy_base,
                    seed_joint_rad=(
                        transfer.joint_targets_rad
                        if transfer.converged else None
                    ),
                )
                if not (lift.converged and transfer.converged and hover.converged):
                    continue
                path = np.asarray(
                    (
                        initial.joint_targets_rad,
                        lift.joint_targets_rad,
                        transfer.joint_targets_rad,
                        hover.joint_targets_rad,
                    )
                )
                maximum_jump = float(np.max(np.abs(np.diff(path, axis=0))))
                margin = float(
                    np.min(
                        np.minimum(
                            path - pose_controller.joint_lower_rad,
                            pose_controller.joint_upper_rad - path,
                        )
                    )
                )
                score = maximum_jump - 0.2 * margin
                if best is None or score < best[0]:
                    best = (score, tuple(initial.joint_targets_rad))
            if best is None:
                raise RuntimeError(
                    "no continuous palm-up pregrasp/transfer IK branch"
                )
            self._palm_up_joint_targets = best[1]
        solution_targets = self._palm_up_joint_targets
        for name, target in zip(
            core.ARM_JOINT_TO_ACTUATOR, solution_targets
        ):
            qpos_address = self.sim.arm.qpos_addresses[name]
            dof_address = self.sim.arm.dof_addresses[name]
            actuator_id = self.sim.arm.actuator_ids[name]
            data.qpos[qpos_address] = target
            data.qvel[dof_address] = 0.0
            data.ctrl[actuator_id] = target
        mujoco.mj_forward(model, data)
        # Recreate the arm controller so its fixed target equals this pose.
        self.sim.arm = core.ArmPositionController(model, data)

    def _pose_in_hand(self) -> tuple[np.ndarray, np.ndarray]:
        data = self.sim.data
        site_position = np.asarray(data.site_xpos[self._grasp_site_id], dtype=np.float64)
        site_rotation = np.asarray(data.site_xmat[self._grasp_site_id], dtype=np.float64).reshape(3, 3)
        fruit_position = np.asarray(data.xpos[self._fruit_body_id], dtype=np.float64)
        fruit_rotation = np.asarray(data.xmat[self._fruit_body_id], dtype=np.float64).reshape(3, 3)
        return site_rotation.T @ (fruit_position - site_position), site_rotation.T @ fruit_rotation

    def _palm_twist(self) -> np.ndarray:
        result = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.sim.model, self.sim.data, mujoco.mjtObj.mjOBJ_BODY,
            self._palm_body_id, result, 0,
        )
        return result

    def _observe(self, *, update_history: bool = True) -> dict[str, np.ndarray]:
        relative_position, relative_rotation = self._pose_in_hand()
        if update_history:
            self._relative_linear_velocity = (
                relative_position - self._previous_relative_position
            ) / self.control_dt
            self._relative_angular_velocity = _rotation_increment(
                self._previous_relative_rotation, relative_rotation
            ) / self.control_dt
            self._previous_relative_position = relative_position.copy()
            self._previous_relative_rotation = relative_rotation.copy()
        actual = np.asarray(self.sim.hand.get_actangle(), dtype=np.float64)
        force = np.asarray(self.sim.get_hand_force_gf(), dtype=np.float64)
        force_delta = force - self._previous_force_gf
        if update_history:
            self._previous_force_gf = force.copy()
        fruit = self._last_randomization.fruit
        phase = np.zeros(len(PHASE_NAMES), dtype=np.float32)
        phase[self._task_state.phase.value] = 1.0
        observation = {
            "fruit_relative_position_m": relative_position.astype(np.float32),
            "fruit_relative_rotation_6d": _rotation_6d(relative_rotation).astype(np.float32),
            "fruit_size_estimate_m": np.asarray((fruit.axial_diameter_m, fruit.radial_diameter_m), dtype=np.float32),
            "fruit_relative_linear_velocity_estimate_m_s": self._relative_linear_velocity.astype(np.float32),
            "fruit_relative_angular_velocity_estimate_rad_s": self._relative_angular_velocity.astype(np.float32),
            "hand_actangle_raw": actual.astype(np.float32),
            "hand_target_raw": self._hand_target_raw.astype(np.float32),
            "hand_tracking_error_raw": (self._hand_target_raw - actual).astype(np.float32),
            "hand_speed_command": self._hand_speed.astype(np.float32),
            "hand_force_gf": force.astype(np.float32),
            "hand_force_delta_gf": force_delta.astype(np.float32),
            "hand_contact_observed": (np.abs(force) >= 10.0).astype(np.float32),
            "palm_twist_world": self._palm_twist().astype(np.float32),
            "previous_action": self._previous_action.copy(),
            "supervisor_phase": phase,
            "supervisor_phase_progress": np.asarray((0.0,), dtype=np.float32),
        }
        if not self.observation_space.contains(observation):
            raise RuntimeError("hand-transfer observation is outside its space")
        return observation

    def _info(self) -> dict[str, Any]:
        data = self.sim.data
        fruit_pos = data.qpos[self._fruit_qpos_adr:self._fruit_qpos_adr + 3].copy()
        fruit_quat = data.qpos[self._fruit_qpos_adr + 3:self._fruit_qpos_adr + 7].copy()
        return {
            "gym_id": ENV_ID,
            "supervisor_phase": self._task_state.phase.name,
            "support_active": bool(data.eq_active[self._support_eq_id]),
            "episode_step": self._episode_step,
            "frame_skip": self._frame_skip,
            "fixed_arm_target_rad": dict(self._arm_reset_target),
            "supervisor_plan_valid": self._supervisor_plan_valid,
            "supervisor_plan_error": self._supervisor_plan_error,
            "palm_up_alignment": float(
                data.geom_xmat[self._palm_support_geom_id]
                .reshape(3, 3)[2, 2]
            ),
            "hand_target_raw": tuple(int(x) for x in self._hand_target_raw),
            "hand_speed_command": tuple(int(x) for x in self._hand_speed),
            "randomization": self._last_randomization.as_info(),
            "task_state": self._task_state.as_info(),
            "fruit_contact": self._contact,
            "fruit_virtual_mechanics": self._mechanics.as_info(),
            "physics_step_failed": bool(self.sim.physics_step_failed),
            "last_error": self.sim.last_error,
            "observation_privileged_state": (
                "mass, friction, exact contacts and damage are info-only"
            ),
            "fruit_actual_qpos_pos": tuple(float(x) for x in fruit_pos),
            "fruit_actual_qpos_quat_wxyz": tuple(float(x) for x in fruit_quat),
        }

    def _plan_fixed_arm_trajectory(self) -> None:
        """Derive fixed lift/hover keyframes from named scene frames.

        Inverse kinematics uses a separate state to leave the current
        simulation pose unchanged.
        """

        controller = RM63EndEffectorPoseController(
            self.sim.model, self.sim.data, self.sim.arm
        )
        position_base, rpy_base = controller.current_pose()
        base_id = self._require(mujoco.mjtObj.mjOBJ_BODY, "rm_63_b_base")
        target_id = self._require(mujoco.mjtObj.mjOBJ_SITE, "target_box_center")
        rotation_base_from_world = np.asarray(
            self.sim.data.xmat[base_id], dtype=np.float64
        ).reshape(3, 3).T
        lift_delta_base = rotation_base_from_world @ np.asarray((0.0, 0.0, 0.08))
        desired_fruit_world = (
            np.asarray(self.sim.data.site_xpos[target_id], dtype=np.float64)
            + np.asarray((0.0, 0.0, 0.10))
        )
        fruit_world = np.asarray(
            self.sim.data.xpos[self._fruit_body_id], dtype=np.float64
        )
        hover_delta_base = rotation_base_from_world @ (
            desired_fruit_world - fruit_world
        )
        lift = controller.solve_pose(position_base + lift_delta_base, rpy_base)
        transfer = controller.solve_pose(
            position_base + 0.5 * (hover_delta_base + lift_delta_base),
            rpy_base,
            seed_joint_rad=lift.joint_targets_rad if lift.converged else None,
        )
        hover = controller.solve_pose(
            position_base + hover_delta_base,
            rpy_base,
            seed_joint_rad=(
                transfer.joint_targets_rad if transfer.converged else None
            ),
        )
        if not lift.converged or not transfer.converged or not hover.converged:
            self._supervisor_targets = {}
            self._supervisor_plan_valid = False
            self._supervisor_plan_error = (
                f"lift={lift.failure_reason};transfer={transfer.failure_reason};"
                f"hover={hover.failure_reason}"
            )
            return
        names = tuple(core.ARM_JOINT_TO_ACTUATOR)
        lift_target = dict(zip(names, map(float, lift.joint_targets_rad)))
        transfer_target = dict(
            zip(names, map(float, transfer.joint_targets_rad))
        )
        hover_target = dict(zip(names, map(float, hover.joint_targets_rad)))
        link6_id = self._require(mujoco.mjtObj.mjOBJ_BODY, "rm_63_b_Link6")
        grasp_local_link = np.asarray(
            self.sim.data.xmat[link6_id], dtype=np.float64
        ).reshape(3, 3).T @ (
            np.asarray(self.sim.data.site_xpos[self._grasp_site_id])
            - np.asarray(self.sim.data.xpos[link6_id])
        )
        current_link_world = np.asarray(
            self.sim.data.xmat[link6_id], dtype=np.float64
        ).reshape(3, 3)
        base_world = np.asarray(
            self.sim.data.xpos[base_id], dtype=np.float64
        )
        best_release: tuple[
            float, tuple[float, ...], tuple[float, ...]
        ] | None = None
        hover_seed = np.asarray(hover.joint_targets_rad, dtype=np.float64)
        for angle_axis in np.linspace(0.0, np.pi, 25):
            axis = np.asarray(
                (np.cos(angle_axis), np.sin(angle_axis), 0.0),
                dtype=np.float64,
            )
            axis_skew = np.asarray(
                ((0.0, -axis[2], axis[1]),
                 (axis[2], 0.0, -axis[0]),
                 (-axis[1], axis[0], 0.0)),
                dtype=np.float64,
            )
            path = [hover_seed]
            seed = hover_seed
            solutions = []
            for flip_angle in (0.5 * np.pi, np.pi):
                rotation = (
                    np.eye(3)
                    + np.sin(flip_angle) * axis_skew
                    + (1.0 - np.cos(flip_angle)) * axis_skew @ axis_skew
                )
                desired_link_world = rotation @ current_link_world
                desired_link_position_world = (
                    desired_fruit_world
                    - desired_link_world @ grasp_local_link
                )
                desired_link_position_base = rotation_base_from_world @ (
                    desired_link_position_world - base_world
                )
                desired_link_rpy_base = rotation_matrix_to_rpy_zyx(
                    rotation_base_from_world @ desired_link_world
                )
                solution = controller.solve_pose(
                    desired_link_position_base,
                    desired_link_rpy_base,
                    seed_joint_rad=seed,
                )
                if not solution.converged:
                    solutions = []
                    break
                seed = np.asarray(solution.joint_targets_rad)
                path.append(seed)
                solutions.append(tuple(float(x) for x in seed))
            if len(solutions) != 2:
                continue
            path_array = np.asarray(path)
            maximum_jump = float(
                np.max(np.abs(np.diff(path_array, axis=0)))
            )
            margin = float(
                np.min(
                    np.minimum(
                        path_array - controller.joint_lower_rad,
                        controller.joint_upper_rad - path_array,
                    )
                )
            )
            score = maximum_jump - 0.1 * margin
            if best_release is None or score < best_release[0]:
                best_release = (score, solutions[0], solutions[1])
        if best_release is None:
            self._supervisor_targets = {}
            self._supervisor_plan_valid = False
            self._supervisor_plan_error = "release_flip_ik_failed"
            return
        self._release_mid_target = dict(zip(names, best_release[1]))
        release_target = dict(zip(names, best_release[2]))
        self._supervisor_targets = {
            HandTransferPhase.LIFT: lift_target,
            HandTransferPhase.TRANSFER: transfer_target,
            HandTransferPhase.HOVER: hover_target,
            HandTransferPhase.RELEASE: release_target,
            HandTransferPhase.SETTLE: release_target,
        }
        self._supervisor_plan_valid = True
        self._supervisor_plan_error = ""

    def _apply_supervisor_phase(self, phase: HandTransferPhase) -> None:
        target = self._supervisor_targets.get(phase)
        if target is not None:
            self._supervisor_start_target = {
                name: float(
                    self.sim.data.qpos[self.sim.arm.qpos_addresses[name]]
                )
                for name in core.ARM_JOINT_TO_ACTUATOR
            }
            self._supervisor_destination = dict(target)
            self._arm_reset_target = dict(self._supervisor_start_target)
            self._supervisor_active_phase = phase

    def _advance_supervisor_target(self) -> None:
        phase = self._task_state.phase
        if (
            phase is HandTransferPhase.RELEASE
            and self._supervisor_active_phase is phase
        ):
            linear = float(
                np.clip(
                    self._task_state.phase_elapsed_s
                    / self._release_flip_duration_s,
                    0.0,
                    1.0,
                )
            )
            if linear <= 0.5:
                local = 2.0 * linear
                alpha = local * local * (3.0 - 2.0 * local)
                start = self._supervisor_start_target
                destination = self._release_mid_target
            else:
                local = 2.0 * linear - 1.0
                alpha = local * local * (3.0 - 2.0 * local)
                start = self._release_mid_target
                destination = self._supervisor_destination
            self._arm_reset_target = {
                name: float(
                    (1.0 - alpha) * start[name]
                    + alpha * destination[name]
                )
                for name in core.ARM_JOINT_TO_ACTUATOR
            }
            return
        durations = {
            HandTransferPhase.LIFT: self.task_evaluator.config.lift_duration_s,
            HandTransferPhase.TRANSFER: self.task_evaluator.config.transfer_duration_s,
            HandTransferPhase.HOVER: self.task_evaluator.config.hover_duration_s,
        }
        duration = durations.get(phase)
        if duration is None or self._supervisor_active_phase is not phase:
            return
        linear = float(np.clip(self._task_state.phase_elapsed_s / duration, 0.0, 1.0))
        alpha = linear * linear * (3.0 - 2.0 * linear)
        self._arm_reset_target = {
            name: float(
                (1.0 - alpha) * self._supervisor_start_target[name]
                + alpha * self._supervisor_destination[name]
            )
            for name in core.ARM_JOINT_TO_ACTUATOR
        }
        
        # Apply transfer disturbance if enabled
        if self._transfer_disturbance_amp_rad > 0.0 and phase in (
            HandTransferPhase.LIFT,
            HandTransferPhase.TRANSFER,
            HandTransferPhase.HOVER,
        ):
            elapsed_in_phase = self._task_state.phase_elapsed_s
            time_since_start = self.sim.simulation_time - self._transfer_disturbance_start_time
            disturbance = self._transfer_disturbance_amp_rad * np.sin(
                2 * np.pi * self._transfer_disturbance_freq_hz * elapsed_in_phase
            )
            for name in core.ARM_JOINT_TO_ACTUATOR:
                self._arm_reset_target[name] += disturbance

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        # Parse options with defaults
        options = options or {}
        sample_id = options.get("sample_id")
        friction_scale_override = options.get("friction_scale_override")
        pose_offset_m = options.get("pose_offset_m", (0.0, 0.0, 0.0))
        pose_offset_quat_wxyz = options.get("pose_offset_quat_wxyz", (1.0, 0.0, 0.0, 0.0))
        split = options.get("split", self._dataset_split or "")
        fruit_quaternion_override_wxyz = options.get("fruit_quaternion_override_wxyz")
        if self._dataset_split and split != self._dataset_split:
            raise ValueError(
                f"env was constructed with dataset_split={self._dataset_split!r}, "
                f"but reset() requested split={split!r}"
            )
        
        # Store transfer disturbance configuration
        transfer_disturbance = options.get("transfer_disturbance", {})
        self._transfer_disturbance_amp_rad = transfer_disturbance.get("amplitude_rad", 0.0)
        self._transfer_disturbance_freq_hz = transfer_disturbance.get("frequency_hz", 0.0)
        self._transfer_disturbance_start_time = self.sim.simulation_time
        
        super().reset(seed=seed)
        self.sim.reset(seed=seed)
        self._initialize_palm_up_pregrasp()
        # RobotSimulation.reset recreates the six hand controllers.
        self.force_limiter = RH56ForceLimiter(self.sim.hand.controllers)
        self._arm_reset_target = dict(self.sim.arm.target_rad)
        self._last_randomization = self.randomizer.reset(
            self.np_random, self.sim.data,
            sample_id=sample_id,
            friction_scale_override=friction_scale_override,
            pose_offset_m=pose_offset_m,
            pose_offset_quat_wxyz=pose_offset_quat_wxyz,
            split=split,
            fruit_quaternion_override_wxyz=fruit_quaternion_override_wxyz,
        )
        self._sync_fruit_and_support(self.randomizer.sample.fruit_quaternion_wxyz)
        
        # Apply additional pose offset if specified
        if np.any(np.array(pose_offset_m) != 0.0) or pose_offset_quat_wxyz != (1.0, 0.0, 0.0, 0.0):
            self.randomizer.apply_pose_offset(
                self.sim.data, 
                pose_offset_m, 
                pose_offset_quat_wxyz
            )

        self._hand_target_raw = np.asarray(self.sim.hand.get_actangle(), dtype=np.int32)
        self._hand_speed = np.full(6, 550, dtype=np.int32)
        self.sim.hand.setspeed(*[int(x) for x in self._hand_speed])
        for actuator_name, raw in zip(HAND_CHANNELS, self._hand_target_raw):
            self.sim.hand.move_to_raw(actuator_name, int(raw))
        self.force_limiter.reset()
        self._previous_action.fill(0.0)
        self._episode_step = 0
        self._phase_index = 0
        self._contact = self.contact_analyzer.analyze(self.sim.data)
        self._mechanics = self.virtual_mechanics.reset(
            simulation_time_s=self.sim.simulation_time
        )
        self._task_state = self.task_evaluator.reset()
        self.reward_evaluator.reset(self._task_state)
        self._plan_fixed_arm_trajectory()
        self._supervisor_start_target = dict(self._arm_reset_target)
        self._supervisor_destination = dict(self._arm_reset_target)
        self._supervisor_active_phase = HandTransferPhase.PREGRASP
        self._previous_force_gf = np.asarray(self.sim.get_hand_force_gf(), dtype=np.float64)
        self._previous_relative_position, self._previous_relative_rotation = self._pose_in_hand()
        self._relative_linear_velocity.fill(0.0)
        self._relative_angular_velocity.fill(0.0)
        return self._observe(update_history=False), self._info()

    def _apply_action(self, action: np.ndarray) -> None:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (12,) or not np.all(np.isfinite(action)):
            raise ValueError("action must be a finite vector with shape (12,)")
        action = np.clip(action, -1.0, 1.0)
        raw_delta = np.rint(action[:6] * self.raw_delta_limit).astype(np.int32)
        self._hand_target_raw = np.asarray(
            [
                np.clip(
                    int(target) + int(delta),
                    core.ACTUATOR_SPECS[name].raw_min,
                    core.ACTUATOR_SPECS[name].raw_max,
                )
                for name, target, delta in zip(HAND_CHANNELS, self._hand_target_raw, raw_delta)
            ],
            dtype=np.int32,
        )
        requested_speed = np.rint(
            self.speed_min + (action[6:] + 1.0) * 0.5 * (self.speed_max - self.speed_min)
        ).astype(np.int32)
        low = np.maximum(self.speed_min, self._hand_speed - self.speed_slew)
        high = np.minimum(self.speed_max, self._hand_speed + self.speed_slew)
        self._hand_speed = np.clip(requested_speed, low, high).astype(np.int32)
        for name, target, speed in zip(HAND_CHANNELS, self._hand_target_raw, self._hand_speed):
            self.sim.hand.set_speed(name, int(speed))
            self.sim.hand.move_to_raw(name, int(target))
        self._previous_action = action.astype(np.float32)

    def step(self, action: np.ndarray):
        previous_action = self._previous_action.copy()
        release_overridden = self._task_state.phase is HandTransferPhase.RELEASE
        if release_overridden:
            # Fixed safe opening: RELEASE is intentionally not learned.
            release_speed = (2.0 * 550.0 - self.speed_min - self.speed_max) / (
                self.speed_max - self.speed_min
            )
            raw_command = (
                -1.0
                if self._task_state.phase_elapsed_s
                >= self._release_flip_duration_s
                else 0.0
            )
            effective_action = np.concatenate(
                (np.full(6, raw_command), np.full(6, release_speed))
            ).astype(np.float32)
        else:
            effective_action = np.asarray(action, dtype=np.float32)
        self._apply_action(effective_action)
        for _ in range(self._frame_skip or 0):
            # The force limiter changes only the speed-limited hand reference.
            force_N = self.sim.get_hand_force_gf() * 0.00980665
            self.force_limiter.apply(force_N)
            self._advance_supervisor_target()
            self.sim.arm.target_rad = dict(self._arm_reset_target)
            self.sim.step_physics()
            if self.sim.physics_step_failed:
                break
            self._contact = self.contact_analyzer.analyze(self.sim.data)
            self._mechanics = self.virtual_mechanics.update(
                self._contact, dt_s=self.sim.dt
            )
            support_active = bool(
                self.sim.data.eq_active[self._support_eq_id]
            )
            previous_phase = self._task_state.phase
            self._task_state = self.task_evaluator.update(
                self.sim.data,
                self._contact,
                self._mechanics,
                support_active=support_active,
                dt_s=self.sim.dt,
            )
            if (
                self._task_state.phase is HandTransferPhase.SUPPORT_REMOVAL
                and support_active
            ):
                self.sim.data.eq_active[self._support_eq_id] = 0
                mujoco.mj_forward(self.sim.model, self.sim.data)
            if self._task_state.phase is not previous_phase:
                if (
                    self._task_state.phase is HandTransferPhase.LIFT
                    and not self._supervisor_plan_valid
                ):
                    self._task_state = self.task_evaluator.force_failure(
                        "SUPERVISOR_IK_FAILED"
                    )
                else:
                    self._apply_supervisor_phase(self._task_state.phase)
        self._episode_step += 1
        self._phase_index = self._task_state.phase.value
        observation = self._observe(update_history=True)
        terminated = bool(
            self.sim.physics_step_failed
            or self._task_state.phase
            in (HandTransferPhase.SUCCESS, HandTransferPhase.FAILURE)
        )
        truncated = bool(
            self._episode_step >= int(np.ceil(self.max_episode_seconds * self.control_hz))
            or self.sim.truncated_reason is not None
        ) and not terminated
        reward, components = self.reward_evaluator.evaluate(
            self._task_state,
            self._contact,
            self._mechanics,
            self._previous_action,
            previous_action,
        )
        info = self._info()
        info["reward"] = {
            "profile": "transfer_reward",
            "components": components,
            "total": reward,
            "task_reward": components["task_reward"],
            "damage_increment": components["damage_increment"],
            "damage_lambda": components["damage_lambda"],
            "learning_reward": components["learning_reward"],
        }
        info["safety"] = {
            "gate_reason": "",
            "utilization": 0.0,
            "rollback_count": 0,
        }
        info["release_action_overridden"] = bool(
            release_overridden
        )
        return observation, reward, terminated, truncated, info

    def close(self) -> None:
        self.sim = None  # type: ignore[assignment]


