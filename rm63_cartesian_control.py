"""Numerical Link6 pose control for the simulated RM63-B arm.

The public pose convention matches the vendor manual:

- position XYZ is expressed in ``rm_63_b_base`` and uses metres;
- orientation RX/RY/RZ uses radians and intrinsic ZYX Euler angles;
- equivalently, ``R = Rz(RZ) @ Ry(RY) @ Rx(RX)``;
- the controlled frame is the ``rm_63_b_Link6`` body frame.

The IK solver operates on private ``MjData`` and never teleports the live
simulation. A converged solution is sent through the existing
``ArmPositionController`` and its MuJoCo position actuators.
"""

from __future__ import annotations

from dataclasses import replace
from value_records import immutable_record
import math
from typing import Sequence

import mujoco
import numpy as np

import rh56_control_core as core


@immutable_record
class IKConfig:
    """Damped least-squares IK parameters, with explicit SI/radian units."""

    max_iterations: int = 300
    damping: float = 0.02
    max_joint_step_rad: float = 0.08
    position_tolerance_m: float = 1e-4
    orientation_tolerance_rad: float = 1e-3
    orientation_weight_m: float = 0.20
    minimum_update_norm_rad: float = 1e-10

    def __post_init__(self) -> None:
        if not isinstance(self.max_iterations, int) or self.max_iterations <= 0:
            raise ValueError("max_iterations must be a positive integer")
        positive_values = {
            "damping": self.damping,
            "max_joint_step_rad": self.max_joint_step_rad,
            "position_tolerance_m": self.position_tolerance_m,
            "orientation_tolerance_rad": self.orientation_tolerance_rad,
            "orientation_weight_m": self.orientation_weight_m,
            "minimum_update_norm_rad": self.minimum_update_norm_rad,
        }
        for name, value in positive_values.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")


@immutable_record
class IKResult:
    """IK result and endpoint diagnostics in base-frame coordinates."""

    converged: bool
    joint_targets_rad: tuple[float, ...]
    position_error_m: float
    orientation_error_rad: float
    iterations: int
    failure_reason: str | None
    command_sent: bool = False

    @property
    def joint_targets_deg(self) -> tuple[float, ...]:
        return tuple(float(value) for value in np.rad2deg(self.joint_targets_rad))


def rpy_zyx_to_rotation_matrix(
    rpy_rad: Sequence[float],
) -> np.ndarray:
    """Convert [RX, RY, RZ] to Rz(RZ) @ Ry(RY) @ Rx(RX)."""
    rpy = np.asarray(rpy_rad, dtype=np.float64)
    if rpy.shape != (3,) or not np.all(np.isfinite(rpy)):
        raise ValueError("target_rpy_rad must contain three finite angles [RX, RY, RZ]")
    rx, ry, rz = rpy
    sx, cx = np.sin(rx), np.cos(rx)
    sy, cy = np.sin(ry), np.cos(ry)
    sz, cz = np.sin(rz), np.cos(rz)
    rotation_x = np.array(
        ((1.0, 0.0, 0.0), (0.0, cx, -sx), (0.0, sx, cx)),
        dtype=np.float64,
    )
    rotation_y = np.array(
        ((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy)),
        dtype=np.float64,
    )
    rotation_z = np.array(
        ((cz, -sz, 0.0), (sz, cz, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    return rotation_z @ rotation_y @ rotation_x


def rotation_matrix_to_rpy_zyx(rotation: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to one [RX, RY, RZ] ZYX-intrinsic branch."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("rotation must be a finite 3 by 3 matrix")
    sin_ry = float(np.clip(-matrix[2, 0], -1.0, 1.0))
    ry = float(np.arcsin(sin_ry))
    cos_ry = float(np.cos(ry))
    if abs(cos_ry) > 1e-8:
        rx = float(np.arctan2(matrix[2, 1], matrix[2, 2]))
        rz = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
    else:
        # At gimbal lock choose RX=0 and preserve an equivalent RZ branch.
        rx = 0.0
        rz = float(np.arctan2(-matrix[0, 1], matrix[1, 1]))
    return np.array((rx, ry, rz), dtype=np.float64)


def _rotation_error_vector(
    target_rotation: np.ndarray,
    current_rotation: np.ndarray,
) -> np.ndarray:
    """Shortest SO(3) rotation vector from current to target, in base frame."""
    error_rotation = target_rotation @ current_rotation.T
    quaternion = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quaternion, error_rotation.reshape(9))
    if quaternion[0] < 0.0:
        quaternion *= -1.0
    vector_norm = float(np.linalg.norm(quaternion[1:]))
    if vector_norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * float(np.arctan2(vector_norm, quaternion[0]))
    return quaternion[1:] * (angle / vector_norm)


class RM63EndEffectorPoseController:
    """Solve base-relative Link6 pose IK and command existing arm actuators."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        arm_controller: core.ArmPositionController,
        *,
        config: IKConfig | None = None,
        base_body_name: str = "rm_63_b_base",
        end_effector_body_name: str = "rm_63_b_Link6",
    ) -> None:
        if data.model is not model:
            raise ValueError("MjData and MjModel do not match")
        if arm_controller.model is not model or arm_controller.data is not data:
            raise ValueError("ArmPositionController must use the same model and data")

        self.model = model
        self.data = data
        self.arm_controller = arm_controller
        self.config = config or IKConfig()
        self.base_body_name = base_body_name
        self.end_effector_body_name = end_effector_body_name
        self.base_body_id = self._required_body_id(base_body_name)
        self.end_effector_body_id = self._required_body_id(
            end_effector_body_name
        )
        self.joint_names = tuple(core.ARM_JOINT_TO_ACTUATOR)
        self.qpos_addresses = np.asarray(
            [arm_controller.qpos_addresses[name] for name in self.joint_names],
            dtype=np.int32,
        )
        self.dof_addresses = np.asarray(
            [arm_controller.dof_addresses[name] for name in self.joint_names],
            dtype=np.int32,
        )
        self.joint_lower_rad, self.joint_upper_rad = self._joint_limits()
        self._ik_data = mujoco.MjData(model)
        self._jacobian_position = np.zeros((3, model.nv), dtype=np.float64)
        self._jacobian_rotation = np.zeros((3, model.nv), dtype=np.float64)

    def _required_body_id(self, body_name: str) -> int:
        body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            body_name,
        )
        if body_id < 0:
            raise RuntimeError(f"IK body not found: {body_name}")
        return body_id

    def _joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        lower: list[float] = []
        upper: list[float] = []
        for joint_name in self.joint_names:
            joint_id = self.arm_controller.joint_ids[joint_name]
            actuator_id = self.arm_controller.actuator_ids[joint_name]
            joint_lower, joint_upper = self.model.jnt_range[joint_id]
            ctrl_lower, ctrl_upper = self.model.actuator_ctrlrange[actuator_id]
            effective_lower = max(float(joint_lower), float(ctrl_lower))
            effective_upper = min(float(joint_upper), float(ctrl_upper))
            if effective_lower >= effective_upper:
                raise RuntimeError(
                    f"{joint_name}: joint and actuator limits do not overlap"
                )
            lower.append(effective_lower)
            upper.append(effective_upper)
        return np.asarray(lower), np.asarray(upper)

    def _copy_live_qpos_to_ik_data(self) -> None:
        self._ik_data.qpos[:] = self.data.qpos
        self._ik_data.qvel[:] = 0.0
        self._ik_data.ctrl[:] = self.data.ctrl

    def _set_ik_arm_qpos(self, joint_values_rad: np.ndarray) -> None:
        self._ik_data.qpos[self.qpos_addresses] = joint_values_rad
        mujoco.mj_forward(self.model, self._ik_data)

    def _relative_pose(
        self,
        data: mujoco.MjData,
    ) -> tuple[np.ndarray, np.ndarray]:
        base_rotation_world = data.xmat[self.base_body_id].reshape(3, 3)
        link_rotation_world = data.xmat[
            self.end_effector_body_id
        ].reshape(3, 3)
        position_base = base_rotation_world.T @ (
            data.xpos[self.end_effector_body_id]
            - data.xpos[self.base_body_id]
        )
        rotation_base = base_rotation_world.T @ link_rotation_world
        return position_base.copy(), rotation_base.copy()

    def current_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return current Link6 [XYZ metres, RX/RY/RZ radians] in base frame."""
        mujoco.mj_forward(self.model, self.data)
        position, rotation = self._relative_pose(self.data)
        return position, rotation_matrix_to_rpy_zyx(rotation)

    def _relative_arm_jacobian(self) -> np.ndarray:
        mujoco.mj_jacBody(
            self.model,
            self._ik_data,
            self._jacobian_position,
            self._jacobian_rotation,
            self.end_effector_body_id,
        )
        base_rotation_world = self._ik_data.xmat[
            self.base_body_id
        ].reshape(3, 3)
        position_jacobian_base = (
            base_rotation_world.T
            @ self._jacobian_position[:, self.dof_addresses]
        )
        rotation_jacobian_base = (
            base_rotation_world.T
            @ self._jacobian_rotation[:, self.dof_addresses]
        )
        return np.vstack((position_jacobian_base, rotation_jacobian_base))

    def solve_pose(
        self,
        target_position_m: Sequence[float],
        target_rpy_rad: Sequence[float],
        *,
        seed_joint_rad: Sequence[float] | None = None,
    ) -> IKResult:
        """Solve one endpoint pose without modifying live qpos or arm targets."""
        target_position = np.asarray(target_position_m, dtype=np.float64)
        if target_position.shape != (3,) or not np.all(
            np.isfinite(target_position)
        ):
            raise ValueError("target_position_m must contain three finite coordinates [X, Y, Z]")
        position_scale = float(np.max(np.abs(target_position)))
        if position_scale > 0.0:
            scaled_norm = float(
                position_scale
                * np.linalg.norm(target_position / position_scale)
            )
            if not np.isfinite(scaled_norm):
                raise ValueError("target_position_m norm overflow")
        target_rotation = rpy_zyx_to_rotation_matrix(target_rpy_rad)

        self._copy_live_qpos_to_ik_data()
        if seed_joint_rad is None:
            joint_values = self.data.qpos[self.qpos_addresses].copy()
        else:
            joint_values = np.asarray(seed_joint_rad, dtype=np.float64)
            if joint_values.shape != (6,) or not np.all(
                np.isfinite(joint_values)
            ):
                raise ValueError("seed_joint_rad must contain six finite angles")
            joint_values = joint_values.copy()
        joint_values = np.clip(
            joint_values,
            self.joint_lower_rad,
            self.joint_upper_rad,
        )

        final_position_error = np.inf
        final_orientation_error = np.inf
        failure_reason: str | None = "maximum_iterations_reached"

        for iteration in range(self.config.max_iterations + 1):
            self._set_ik_arm_qpos(joint_values)
            current_position, current_rotation = self._relative_pose(
                self._ik_data
            )
            position_error = target_position - current_position
            orientation_error = _rotation_error_vector(
                target_rotation,
                current_rotation,
            )
            final_position_error = float(np.linalg.norm(position_error))
            final_orientation_error = float(np.linalg.norm(orientation_error))

            if not np.isfinite(
                final_position_error + final_orientation_error
            ):
                failure_reason = "non_finite_pose_error"
                break
            if (
                final_position_error <= self.config.position_tolerance_m
                and final_orientation_error
                <= self.config.orientation_tolerance_rad
            ):
                return IKResult(
                    converged=True,
                    joint_targets_rad=tuple(float(v) for v in joint_values),
                    position_error_m=final_position_error,
                    orientation_error_rad=final_orientation_error,
                    iterations=iteration,
                    failure_reason=None,
                )
            if iteration == self.config.max_iterations:
                break

            jacobian = self._relative_arm_jacobian()
            weighted_jacobian = jacobian.copy()
            weighted_jacobian[3:, :] *= self.config.orientation_weight_m
            weighted_error = np.concatenate(
                (
                    position_error,
                    orientation_error * self.config.orientation_weight_m,
                )
            )
            damping_matrix = (
                self.config.damping**2 * np.eye(6, dtype=np.float64)
            )
            try:
                task_update = np.linalg.solve(
                    weighted_jacobian @ weighted_jacobian.T + damping_matrix,
                    weighted_error,
                )
            except np.linalg.LinAlgError:
                failure_reason = "damped_linear_solve_failed"
                break
            joint_update = weighted_jacobian.T @ task_update
            joint_update = np.clip(
                joint_update,
                -self.config.max_joint_step_rad,
                self.config.max_joint_step_rad,
            )
            if not np.all(np.isfinite(joint_update)):
                failure_reason = "non_finite_joint_update"
                break
            next_joint_values = np.clip(
                joint_values + joint_update,
                self.joint_lower_rad,
                self.joint_upper_rad,
            )
            if (
                np.linalg.norm(next_joint_values - joint_values)
                < self.config.minimum_update_norm_rad
            ):
                failure_reason = "ik_stalled_at_joint_limits_or_singularity"
                joint_values = next_joint_values
                break
            joint_values = next_joint_values

        return IKResult(
            converged=False,
            joint_targets_rad=tuple(float(v) for v in joint_values),
            position_error_m=final_position_error,
            orientation_error_rad=final_orientation_error,
            iterations=min(iteration, self.config.max_iterations),
            failure_reason=failure_reason,
        )

    def command_pose(
        self,
        target_position_m: Sequence[float],
        target_rpy_rad: Sequence[float],
        *,
        simulation_time: float,
        command_name: str = "link6_pose",
        seed_joint_rad: Sequence[float] | None = None,
        emit_command_log: bool = True,
    ) -> IKResult:
        """Solve IK and send a converged solution to ArmPositionController."""
        result = self.solve_pose(
            target_position_m,
            target_rpy_rad,
            seed_joint_rad=seed_joint_rad,
        )
        if not result.converged:
            return result
        # ArmPositionController exposes a degree API. Keep exact boundary
        # solutions one floating-point value inside the effective range so
        # rad -> deg -> rad roundoff cannot make a valid IK result fail its
        # strict MJCF range check.
        command_joint_rad = np.clip(
            np.asarray(result.joint_targets_rad, dtype=np.float64),
            np.nextafter(self.joint_lower_rad, self.joint_upper_rad),
            np.nextafter(self.joint_upper_rad, self.joint_lower_rad),
        )
        command_joint_deg = np.rad2deg(command_joint_rad)
        controller_target_rad = np.asarray(
            [math.radians(float(value)) for value in command_joint_deg],
            dtype=np.float64,
        )
        if (
            not np.all(np.isfinite(controller_target_rad))
            or np.any(controller_target_rad < self.joint_lower_rad)
            or np.any(controller_target_rad > self.joint_upper_rad)
        ):
            return replace(
                result,
                converged=False,
                joint_targets_rad=tuple(
                    float(value) for value in controller_target_rad
                ),
                failure_reason="degree_command_round_trip_out_of_range",
            )
        target_deg = {
            joint_name: float(value_deg)
            for joint_name, value_deg in zip(
                self.joint_names,
                command_joint_deg,
            )
        }
        self.arm_controller.command_deg(
            core.ArmMotionCommand(
                target_deg=target_deg,
                name=command_name,
            ),
            simulation_time=simulation_time,
            emit_log=emit_command_log,
        )
        return replace(
            result,
            joint_targets_rad=tuple(
                float(value) for value in controller_target_rad
            ),
            command_sent=True,
        )
