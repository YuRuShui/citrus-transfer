"""Behavioral non-backdrive hold for the simulated RH56.

The real RH56 transmission holds its reached position against an opening
load.  A MuJoCo position actuator alone does not reproduce that behavior:
finite ``kp`` always permits a load-dependent steady-state position error.

This controller therefore latches the greatest reached closing angle and
adds a bounded, opening-only brake torque while the channel is closing or
holding.  Explicit opening commands release the brake until a later explicit
closing command re-arms it.  It never writes ``qpos`` or ``qvel`` and is
intentionally a behavioral transmission model, not an identified
motor/gearbox model.
"""

from __future__ import annotations

from value_records import immutable_record
from typing import Mapping, Protocol

import mujoco
import numpy as np

from rh56_force_limiter import RH56_FORCE_LIMIT_ACTUATOR_NAMES


class _HandController(Protocol):
    active: bool
    direction: str | None
    joint_id: int
    q_ref: float

    def get_actual_qpos(self) -> float: ...


@immutable_record
class RH56NonBackdriveConfig:
    """Engineering parameters for the unilateral virtual brake."""

    enabled: bool = True
    proportional_gain_Nm_per_rad: float = 2000.0
    integral_gain_Nm_per_rad_s: float = 8000.0
    damping_gain_Nm_per_rad_s: float = 5.0
    brake_torque_limits_Nm: tuple[float, ...] = (
        8.0,
        8.0,
        8.0,
        8.0,
        12.0,
        12.0,
    )

    def __post_init__(self) -> None:
        gains = np.asarray(
            (
                self.proportional_gain_Nm_per_rad,
                self.integral_gain_Nm_per_rad_s,
                self.damping_gain_Nm_per_rad_s,
            ),
            dtype=np.float64,
        )
        limits = np.asarray(self.brake_torque_limits_Nm, dtype=np.float64)
        if not np.all(np.isfinite(gains)) or np.any(gains < 0.0):
            raise ValueError("Non-backdrive gains must be finite and nonnegative")
        if limits.shape != (6,):
            raise ValueError("brake_torque_limits_Nm must contain six channel limits")
        if not np.all(np.isfinite(limits)) or np.any(limits <= 0.0):
            raise ValueError("Brake torque limits must be positive and finite")


class RH56NonBackdriveHold:
    """Apply a bounded unilateral brake to the six driven RH56 joints."""

    mode = "bounded_unilateral_virtual_brake"

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        controllers: Mapping[str, _HandController],
        config: RH56NonBackdriveConfig | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self.config = config or RH56NonBackdriveConfig()
        self._controllers = tuple(
            controllers[name] for name in RH56_FORCE_LIMIT_ACTUATOR_NAMES
        )
        self._dof_addresses = np.asarray(
            [
                int(model.jnt_dofadr[controller.joint_id])
                for controller in self._controllers
            ],
            dtype=np.int32,
        )
        self._limits_Nm = np.asarray(
            self.config.brake_torque_limits_Nm, dtype=np.float64
        )
        self._latch_q = np.zeros(6, dtype=np.float64)
        self._integral_error = np.zeros(6, dtype=np.float64)
        self._last_brake_torque_Nm = np.zeros(6, dtype=np.float64)
        # A release must persist after the speed-limited opening reference
        # arrives.  Otherwise a position servo at its open limit fights a
        # newly re-engaged unilateral brake and can chatter.
        self._released_for_opening = np.zeros(6, dtype=bool)
        self._saturated = np.zeros(6, dtype=bool)
        self.reset()

    def reset(self) -> None:
        """Reset all episode-local brake state to current joint positions."""

        self._remove_previous_torque()
        self._latch_q[:] = [
            controller.get_actual_qpos()
            for controller in self._controllers
        ]
        self._integral_error.fill(0.0)
        self._released_for_opening.fill(False)
        self._saturated.fill(False)

    def _remove_previous_torque(self) -> None:
        if not hasattr(self, "_last_brake_torque_Nm"):
            return
        self.data.qfrc_applied[self._dof_addresses] -= (
            self._last_brake_torque_Nm
        )
        self._last_brake_torque_Nm.fill(0.0)

    def clear_applied_torque(self) -> None:
        """Remove only this controller's last torque from ``qfrc_applied``."""

        self._remove_previous_torque()

    def apply(self, simulation_dt: float) -> None:
        """Apply brake torque before one ``mj_step`` call."""

        dt = float(simulation_dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("simulation_dt must be positive and finite")

        self._remove_previous_torque()
        self._saturated.fill(False)
        if not self.config.enabled:
            return

        kp = self.config.proportional_gain_Nm_per_rad
        ki = self.config.integral_gain_Nm_per_rad_s
        kd = self.config.damping_gain_Nm_per_rad_s

        for index, (controller, dof_address) in enumerate(
            zip(self._controllers, self._dof_addresses)
        ):
            actual_q = controller.get_actual_qpos()
            explicit_opening = bool(
                controller.active and controller.direction == "open"
            )
            explicit_closing = bool(
                controller.active and controller.direction == "close"
            )
            if explicit_opening:
                self._released_for_opening[index] = True

            if explicit_closing and self._released_for_opening[index]:
                # A new closing reference is the only event that re-arms the
                # brake after an explicit opening sequence.  Start from the
                # reached state so no stale latch/integral is applied.
                self._released_for_opening[index] = False
                self._latch_q[index] = actual_q
                self._integral_error[index] = 0.0

            if self._released_for_opening[index]:
                self._latch_q[index] = actual_q
                self._integral_error[index] = 0.0
                continue

            # Closing motion may advance the latch up to the commanded
            # reference. Servo overshoot must not ratchet the brake closed.
            reached_q = min(actual_q, float(controller.q_ref))
            self._latch_q[index] = max(
                self._latch_q[index], reached_q
            )
            opening_error = max(0.0, self._latch_q[index] - actual_q)
            opening_speed = max(
                0.0, -float(self.data.qvel[dof_address])
            )
            limit = self._limits_Nm[index]
            if actual_q > self._latch_q[index] + 1e-6:
                # Once the joint rebounds past the latch, stale integral
                # torque would actively over-close the finger.
                self._integral_error[index] = 0.0
            elif ki > 0.0:
                maximum_integral = limit / ki
                self._integral_error[index] = min(
                    maximum_integral,
                    self._integral_error[index] + opening_error * dt,
                )

            requested_torque = (
                kp * opening_error
                + ki * self._integral_error[index]
                + kd * opening_speed
            )
            brake_torque = float(
                np.clip(requested_torque, 0.0, limit)
            )
            self._last_brake_torque_Nm[index] = brake_torque
            self._saturated[index] = brake_torque >= limit - 1e-9
            self.data.qfrc_applied[dof_address] += brake_torque

    def diagnostics(self) -> dict[str, object]:
        actual_q = np.asarray(
            [
                controller.get_actual_qpos()
                for controller in self._controllers
            ],
            dtype=np.float64,
        )
        return {
            "enabled": self.config.enabled,
            "mode": self.mode,
            "actuator_order": RH56_FORCE_LIMIT_ACTUATOR_NAMES,
            "latch_q_rad": tuple(float(value) for value in self._latch_q),
            "opening_error_rad": tuple(
                float(value)
                for value in np.maximum(0.0, self._latch_q - actual_q)
            ),
            "brake_torque_Nm": tuple(
                float(value) for value in self._last_brake_torque_Nm
            ),
            "brake_torque_limits_Nm": tuple(
                float(value) for value in self._limits_Nm
            ),
            "released_for_opening_channels": tuple(
                name
                for name, released in zip(
                    RH56_FORCE_LIMIT_ACTUATOR_NAMES,
                    self._released_for_opening,
                )
                if released
            ),
            "saturated_channels": tuple(
                name
                for name, saturated in zip(
                    RH56_FORCE_LIMIT_ACTUATOR_NAMES, self._saturated
                )
                if saturated
            ),
            "writes_qpos": False,
            "engineering_model_not_identified_torque": True,
        }
