"""Firmware-style RH56 force-limited closing for the fixed Gym environment.

This module limits the speed-limited position reference, not MuJoCo actuator
torque.  It mirrors the documented RH56 FORCE_SET behavior: a closing finger
slows near its force threshold and stops advancing its reference at the
threshold, while opening remains available.
"""

from __future__ import annotations

from value_records import immutable_record
from typing import Final, Mapping, Protocol

import numpy as np

from rh56_force_sensing import RH56_FORCE_CHANNEL_NAMES


RH56_FORCE_LIMIT_ACTUATOR_NAMES: Final[tuple[str, ...]] = (
    "RH56_little_flex",
    "RH56_ring_flex",
    "RH56_middle_flex",
    "RH56_index_flex",
    "RH56_thumb_flex",
    "RH56_thumb_abd",
)

# RH56DFX publishes 10 N for the four-finger item and 15 N for the thumb item.
# It does not publish six independently calibrated channel limits. The fixed
# environment therefore assigns 10 N to each flex channel and 15 N to both
# virtual thumb channels as an explicit engineering approximation.
DEFAULT_RH56_FORCE_LIMITS_N: Final[tuple[float, ...]] = (
    10.0,
    10.0,
    10.0,
    10.0,
    15.0,
    15.0,
)


class _SpeedLimitedPositionController(Protocol):
    active: bool
    direction: str | None
    speed_cmd: float
    angular_velocity: float

    def get_angular_velocity(
        self,
        direction: str,
        speed_cmd: float | None = None,
    ) -> float: ...


@immutable_record
class RH56ForceLimiterConfig:
    """Configuration in hardware channel order."""

    enabled: bool = True
    force_limits_N: tuple[float, ...] = DEFAULT_RH56_FORCE_LIMITS_N
    soft_start_ratio: float = 0.95
    release_ratio: float = 0.9

    def __post_init__(self) -> None:
        limits = np.asarray(self.force_limits_N, dtype=np.float64)
        if limits.shape != (len(RH56_FORCE_CHANNEL_NAMES),):
            raise ValueError("force_limits_N must contain six channel limits")
        if not np.all(np.isfinite(limits)) or np.any(limits <= 0.0):
            raise ValueError("force_limits_N must contain six positive finite values")
        if (
            not np.isfinite(self.soft_start_ratio)
            or not 0.0 <= self.soft_start_ratio < 1.0
        ):
            raise ValueError("soft_start_ratio must be in [0, 1)")
        if (
            not np.isfinite(self.release_ratio)
            or not 0.0 <= self.release_ratio < 1.0
        ):
            raise ValueError("release_ratio must be in [0, 1)")


class RH56ForceLimiter:
    """Apply force feedback to six RH56 position-reference controllers."""

    mode = "firmware_style_position_reference_limit"

    def __init__(
        self,
        controllers: Mapping[str, _SpeedLimitedPositionController],
        config: RH56ForceLimiterConfig | None = None,
    ) -> None:
        self.config = config or RH56ForceLimiterConfig()
        missing = tuple(
            name
            for name in RH56_FORCE_LIMIT_ACTUATOR_NAMES
            if name not in controllers
        )
        if missing:
            raise ValueError(f"Missing actuator controllers: {missing}")
        self._controllers = tuple(
            controllers[name] for name in RH56_FORCE_LIMIT_ACTUATOR_NAMES
        )
        self._limits_N = np.asarray(
            self.config.force_limits_N, dtype=np.float64
        )
        self._hard_latched = np.zeros(6, dtype=bool)
        self._velocity_scale = np.ones(6, dtype=np.float64)
        self._soft_limited = np.zeros(6, dtype=bool)
        self._last_force_N = np.zeros(6, dtype=np.float64)

    def reset(self) -> None:
        """Clear episode-local hysteresis without changing hand targets."""

        self._hard_latched.fill(False)
        self._velocity_scale.fill(1.0)
        self._soft_limited.fill(False)
        self._last_force_N.fill(0.0)

    def apply(self, measured_force_N: np.ndarray) -> None:
        """Limit the next physics-step reference velocity in-place."""

        forces = np.asarray(measured_force_N, dtype=np.float64)
        if forces.shape != self._limits_N.shape:
            raise ValueError("measured_force_N must contain six channel values")
        if not np.all(np.isfinite(forces)):
            raise ValueError("measured_force_N must be finite")
        self._last_force_N = forces.copy()
        positive_forces = np.maximum(forces, 0.0)

        for index, controller in enumerate(self._controllers):
            self._velocity_scale[index] = 1.0
            self._soft_limited[index] = False

            if not controller.active or controller.direction not in (
                "close",
                "open",
            ):
                self._hard_latched[index] = False
                continue

            nominal_velocity = controller.get_angular_velocity(
                controller.direction,
                controller.speed_cmd,
            )
            controller.angular_velocity = nominal_velocity

            # Opening must always remain available so that force can unload.
            if not self.config.enabled or controller.direction == "open":
                self._hard_latched[index] = False
                continue

            force_N = positive_forces[index]
            limit_N = self._limits_N[index]
            release_N = self.config.release_ratio * limit_N
            soft_start_N = self.config.soft_start_ratio * limit_N

            if self._hard_latched[index] and force_N > release_N:
                scale = 0.0
            else:
                if self._hard_latched[index]:
                    self._hard_latched[index] = False
                if force_N >= limit_N:
                    self._hard_latched[index] = True
                    scale = 0.0
                elif force_N > soft_start_N:
                    scale = (limit_N - force_N) / (
                        limit_N - soft_start_N
                    )
                    self._soft_limited[index] = True
                else:
                    scale = 1.0

            self._velocity_scale[index] = float(np.clip(scale, 0.0, 1.0))
            controller.angular_velocity = (
                nominal_velocity * self._velocity_scale[index]
            )

    def diagnostics(
        self,
        measured_force_N: np.ndarray | None = None,
    ) -> dict[str, object]:
        """Return current measurements and limiter state for ``info``."""

        forces = (
            self._last_force_N
            if measured_force_N is None
            else np.asarray(measured_force_N, dtype=np.float64)
        )
        if forces.shape != self._limits_N.shape:
            raise ValueError("measured_force_N must contain six channel values")
        if not np.all(np.isfinite(forces)):
            raise ValueError("measured_force_N must be finite")
        positive_forces = np.maximum(forces, 0.0)
        warning_mask = positive_forces >= self._limits_N

        return {
            "enabled": self.config.enabled,
            "mode": self.mode,
            "channel_order": RH56_FORCE_CHANNEL_NAMES,
            "actuator_order": RH56_FORCE_LIMIT_ACTUATOR_NAMES,
            "measured_force_N": tuple(float(value) for value in forces),
            "force_limits_N": tuple(float(value) for value in self._limits_N),
            "force_utilization": tuple(
                float(value)
                for value in positive_forces / self._limits_N
            ),
            "soft_start_ratio": self.config.soft_start_ratio,
            "release_ratio": self.config.release_ratio,
            "velocity_scale": tuple(
                float(value) for value in self._velocity_scale
            ),
            "soft_limited_channels": tuple(
                name
                for name, limited in zip(
                    RH56_FORCE_CHANNEL_NAMES, self._soft_limited
                )
                if limited
            ),
            "hard_limited_channels": tuple(
                name
                for name, limited in zip(
                    RH56_FORCE_CHANNEL_NAMES, self._hard_latched
                )
                if limited
            ),
            "warning_channels": tuple(
                name
                for name, warning in zip(
                    RH56_FORCE_CHANNEL_NAMES, warning_mask
                )
                if warning
            ),
            "writes_qpos": False,
            "physical_actuator_force_limit": False,
            "per_channel_limits_are_engineering_assignment": True,
            "thumb_abd_limit_is_engineering_assignment": True,
        }
