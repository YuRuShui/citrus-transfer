"""Reusable MuJoCo runtime for the tabletop RM63-B, D435i and RH56."""

from __future__ import annotations

from value_records import immutable_record
from typing import Optional

import mujoco
import numpy as np

import rh56_control_core as core
from rh56_force_sensing import RH56ForceSensor
from rh56_nonbackdrive import RH56NonBackdriveHold


@immutable_record
class RuntimeConfig:
    """Low-level simulation runtime configuration."""

    xml_file: str = "scene.xml"
    max_total_sim_time_s: float = 21.0


class RobotSimulation:
    """Resettable arm/hand simulation without a high-level task controller."""

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or RuntimeConfig()
        if (
            not np.isfinite(self.config.max_total_sim_time_s)
            or self.config.max_total_sim_time_s <= 0.0
        ):
            raise ValueError("max_total_sim_time_s must be positive and finite")

        core.validate_calibration_tables()
        self.model = mujoco.MjModel.from_xml_path(self.config.xml_file)
        self.model.vis.map.znear = 0.005
        self.hand_force_sensor = RH56ForceSensor(self.model)
        self.dt = float(self.model.opt.timestep)
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise RuntimeError(f"Invalid MuJoCo timestep: {self.dt!r}")

        self.data: mujoco.MjData
        self.arm: core.ArmPositionController
        self.hand: core.RH56HandSpeedController
        self.hand_nonbackdrive: RH56NonBackdriveHold
        self.episode_start_sim_time = 0.0
        self.physics_step_count = 0
        self.physics_step_failed = False
        self.last_error: Optional[str] = None
        self.truncated_reason: Optional[str] = None
        self.reset()

    def reset(self, seed: int | None = None) -> np.ndarray:
        del seed
        self.data = mujoco.MjData(self.model)
        initial_joint_angles = core.build_initial_joint_angles(
            self.model,
            core.HAND_GRASP_COMMANDS,
        )
        core.set_init_state(
            model=self.model,
            data=self.data,
            joint_angles=initial_joint_angles,
            sync_position_actuators=True,
        )
        mujoco.mj_forward(self.model, self.data)
        self.arm = core.ArmPositionController(self.model, self.data)
        self.hand = core.RH56HandSpeedController(self.model, self.data)
        self.hand_nonbackdrive = RH56NonBackdriveHold(
            self.model,
            self.data,
            self.hand.controllers,
        )
        self.episode_start_sim_time = float(self.data.time)
        self.physics_step_count = 0
        self.physics_step_failed = False
        self.last_error = None
        self.truncated_reason = None
        return self.get_observation()

    @property
    def simulation_time(self) -> float:
        return float(self.data.time)

    @property
    def episode_sim_time(self) -> float:
        return self.simulation_time - self.episode_start_sim_time

    @property
    def is_success(self) -> bool:
        return False

    @property
    def is_failure(self) -> bool:
        return self.physics_step_failed

    @property
    def is_terminal(self) -> bool:
        return self.physics_step_failed

    def step_physics(self, *, run_behavior_tree: bool = False) -> None:
        if run_behavior_tree:
            raise RuntimeError("No high-level task controller is configured")
        if self.physics_step_failed:
            return

        try:
            self.arm.update()
            self.hand.update_all(self.dt)
            self.hand_nonbackdrive.apply(self.dt)
            mujoco.mj_step(self.model, self.data)
            self.physics_step_count += 1
            self.arm.observe(self.simulation_time)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.physics_step_failed = True
            self.arm.stop_and_hold(
                self.simulation_time,
                reason=self.last_error,
            )
            self.hand.stop_all_and_hold()
            return

        if self.episode_sim_time >= self.config.max_total_sim_time_s:
            self.truncate_episode("Simulation time limit reached")

    def advance(
        self,
        physics_steps: int,
        *,
        run_behavior_tree: bool = False,
        stop_on_terminal: bool = True,
    ) -> int:
        if not isinstance(physics_steps, int) or physics_steps <= 0:
            raise ValueError("physics_steps must be a positive integer")
        executed = 0
        for _ in range(physics_steps):
            self.step_physics(run_behavior_tree=run_behavior_tree)
            executed += 1
            if stop_on_terminal and self.is_terminal:
                break
        return executed

    def truncate_episode(self, reason: str) -> None:
        if self.truncated_reason is not None:
            return
        self.truncated_reason = str(reason)
        self.arm.stop_and_hold(self.simulation_time, reason=reason)
        self.hand.stop_all_and_hold()

    def observation_names(self) -> tuple[str, ...]:
        return ("sim_time",)

    def get_observation(self) -> np.ndarray:
        return np.asarray((self.simulation_time,), dtype=np.float32)

    def get_hand_force_gf(self) -> np.ndarray:
        return self.hand_force_sensor.read_gf(self.data)

    def get_hand_actangle_raw(self) -> tuple[int, ...]:
        return self.hand.get_actangle()

    def get_info(self) -> dict[str, object]:
        hand_force_gf = self.get_hand_force_gf()
        return {
            "simulation_time": self.simulation_time,
            "episode_sim_time": self.episode_sim_time,
            "physics_step_count": self.physics_step_count,
            "is_success": False,
            "is_failure": self.is_failure,
            "truncated_reason": self.truncated_reason,
            "physics_step_failed": self.physics_step_failed,
            "last_error": self.last_error,
            "hand_force_channel_names": self.hand_force_sensor.channel_names,
            "hand_force_gf": tuple(float(value) for value in hand_force_gf),
            "hand_force_unit": self.hand_force_sensor.unit,
            "hand_force_source": "mjData.cfrc_ext_local_axis_projection",
            "hand_actangle_channel_names": core.GET_ACTANGLE_CHANNEL_NAMES,
            "hand_actangle_raw": self.get_hand_actangle_raw(),
            "hand_actangle_unit": "raw",
            "hand_actangle_source": "actual_qpos_inverse_calibration",
        }
