"""Task semantics for RH56-only citrus grasp, hold, transfer and release."""

from __future__ import annotations

from dataclasses import asdict, replace
from value_records import immutable_record
from enum import Enum

import mujoco
import numpy as np

from fruit_contact_analysis import FruitContactSnapshot
from fruit_virtual_mechanics import FruitVirtualMechanicsSnapshot


class HandTransferPhase(Enum):
    PREGRASP = 0
    SUPPORTED_GRASP_VERIFICATION = 1
    SUPPORT_REMOVAL = 2
    UNSUPPORTED_GRASP_VERIFICATION = 3
    LIFT = 4
    TRANSFER = 5
    HOVER = 6
    RELEASE = 7
    SETTLE = 8
    SUCCESS = 9
    FAILURE = 10


@immutable_record
class HandTransferTaskConfig:
    """Thresholds and timing criteria for grasp stability and task transitions."""

    finger_contact_force_N: float = 0.35
    total_finger_force_N: float = 1.5
    minimum_contacting_fingers: int = 3
    # This engineering threshold applies to the aggregate normal-force ratio.
    minimum_opposition_ratio: float = 0.12
    maximum_compression_force_N: float = 45.0
    maximum_relative_speed_m_s: float = 0.02
    # Fixed-arm acceleration produces a short relative-speed transient.  This
    # phase-specific ceiling works with the confirmation timer below.
    maximum_transfer_relative_speed_m_s: float = 0.15
    # The 2 mm probe proxy is uncalibrated for broad silicone contacts.
    # The default task records it for diagnostics only.
    puncture_damage_hard_failure: bool = False
    supported_grasp_hold_s: float = 0.40
    detached_hold_s: float = 0.30
    transfer_grasp_loss_confirm_s: float = 0.15
    lift_duration_s: float = 1.0
    transfer_duration_s: float = 2.0
    hover_duration_s: float = 0.5
    # Includes a 2 s fixed wrist flip followed by 1 s fixed opening.
    release_duration_s: float = 3.0
    settle_duration_s: float = 0.4
    drop_height_m: float = 0.75
    target_half_extents_m: tuple[float, float, float] = (
        0.190,
        0.135,
        0.0675,
    )


@immutable_record
class HandTransferTaskSnapshot:
    phase: HandTransferPhase
    phase_elapsed_s: float
    stable_grasp_candidate: bool
    supported_grasp_verified: bool
    detached_hold_verified: bool
    thumb_active: bool
    active_finger_count: int
    total_finger_force_N: float
    opposition_ratio: float
    relative_speed_m_s: float
    support_active: bool
    fruit_in_target: bool
    failure_reason: str

    def as_info(self) -> dict[str, object]:
        result = asdict(self)
        result["phase"] = self.phase.name
        return result


class HandTransferTaskEvaluator:
    """Pure task-state evaluator; it never writes actuator or equality state."""

    def __init__(
        self,
        model: mujoco.MjModel,
        config: HandTransferTaskConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or HandTransferTaskConfig()
        self.fruit_body_id = self._require(
            mujoco.mjtObj.mjOBJ_BODY, "orange"
        )
        self.hand_body_id = self._require(
            mujoco.mjtObj.mjOBJ_BODY, "RH56_hand"
        )
        self.target_site_id = self._require(
            mujoco.mjtObj.mjOBJ_SITE, "target_box_center"
        )
        self.reset()

    def reset(self) -> HandTransferTaskSnapshot:
        self.phase = HandTransferPhase.PREGRASP
        self.phase_elapsed_s = 0.0
        self._stable_duration_s = 0.0
        self._grasp_loss_duration_s = 0.0
        self.supported_grasp_verified = False
        self.detached_hold_verified = False
        self.failure_reason = ""
        self._last_snapshot = HandTransferTaskSnapshot(
            phase=self.phase,
            phase_elapsed_s=0.0,
            stable_grasp_candidate=False,
            supported_grasp_verified=False,
            detached_hold_verified=False,
            thumb_active=False,
            active_finger_count=0,
            total_finger_force_N=0.0,
            opposition_ratio=0.0,
            relative_speed_m_s=0.0,
            support_active=True,
            fruit_in_target=False,
            failure_reason="",
        )
        return self._last_snapshot

    def update(
        self,
        data: mujoco.MjData,
        contact: FruitContactSnapshot,
        mechanics: FruitVirtualMechanicsSnapshot,
        *,
        support_active: bool,
        dt_s: float,
    ) -> HandTransferTaskSnapshot:
        dt = float(dt_s)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt_s must be finite and positive")

        finger_forces = contact.normal_force_by_finger_N
        active = {
            name: float(force) >= self.config.finger_contact_force_N
            for name, force in finger_forces.items()
        }
        active_count = sum(active.values())
        thumb_active = bool(active.get("thumb", False))
        total_finger_force = float(sum(finger_forces.values()))
        relative_speed = self._relative_speed(data)
        speed_limit = (
            self.config.maximum_transfer_relative_speed_m_s
            if self.phase in (
                HandTransferPhase.LIFT,
                HandTransferPhase.TRANSFER,
                HandTransferPhase.HOVER,
            )
            else self.config.maximum_relative_speed_m_s
        )
        stable = (
            thumb_active
            and active_count >= self.config.minimum_contacting_fingers
            and total_finger_force >= self.config.total_finger_force_N
            and contact.opposition_ratio
            >= self.config.minimum_opposition_ratio
            and contact.equivalent_compression_force_N
            <= self.config.maximum_compression_force_N
            and relative_speed <= speed_limit
            and not mechanics.compression_damage_latched
            and not (
                self.config.puncture_damage_hard_failure
                and mechanics.puncture_damage_latched
            )
        )
        fruit_in_target = self._fruit_in_target(data)

        if self.phase not in (
            HandTransferPhase.SUCCESS,
            HandTransferPhase.FAILURE,
        ):
            self.phase_elapsed_s += dt
            if mechanics.compression_damage_latched:
                self._fail("COMPRESSION_DAMAGE")
            elif (
                self.config.puncture_damage_hard_failure
                and mechanics.puncture_damage_latched
            ):
                self._fail("PUNCTURE_DAMAGE")
            elif float(data.xpos[self.fruit_body_id, 2]) < (
                self.config.drop_height_m
            ):
                self._fail("FRUIT_DROPPED")
            else:
                self._advance(stable, support_active, fruit_in_target, dt)

        self._last_snapshot = HandTransferTaskSnapshot(
            phase=self.phase,
            phase_elapsed_s=float(self.phase_elapsed_s),
            stable_grasp_candidate=bool(stable),
            supported_grasp_verified=self.supported_grasp_verified,
            detached_hold_verified=self.detached_hold_verified,
            thumb_active=thumb_active,
            active_finger_count=int(active_count),
            total_finger_force_N=total_finger_force,
            opposition_ratio=float(contact.opposition_ratio),
            relative_speed_m_s=relative_speed,
            support_active=bool(support_active),
            fruit_in_target=fruit_in_target,
            failure_reason=self.failure_reason,
        )
        return self._last_snapshot

    def _advance(
        self,
        stable: bool,
        support_active: bool,
        fruit_in_target: bool,
        dt: float,
    ) -> None:
        if self.phase is HandTransferPhase.PREGRASP:
            if stable:
                self._set_phase(HandTransferPhase.SUPPORTED_GRASP_VERIFICATION)
                self._stable_duration_s = dt
            return
        if self.phase is HandTransferPhase.SUPPORTED_GRASP_VERIFICATION:
            self._stable_duration_s = (
                self._stable_duration_s + dt if stable else 0.0
            )
            if not stable:
                self._set_phase(HandTransferPhase.PREGRASP)
            elif (
                self._stable_duration_s
                >= self.config.supported_grasp_hold_s
            ):
                self.supported_grasp_verified = True
                self._set_phase(HandTransferPhase.SUPPORT_REMOVAL)
            return
        if self.phase is HandTransferPhase.SUPPORT_REMOVAL:
            if not support_active:
                self._stable_duration_s = 0.0
                self._set_phase(HandTransferPhase.UNSUPPORTED_GRASP_VERIFICATION)
            return
        if self.phase is HandTransferPhase.UNSUPPORTED_GRASP_VERIFICATION:
            self._stable_duration_s = (
                self._stable_duration_s + dt if stable else 0.0
            )
            if self._stable_duration_s >= self.config.detached_hold_s:
                self.detached_hold_verified = True
                self._set_phase(HandTransferPhase.LIFT)
            return
        durations = {
            HandTransferPhase.LIFT: (
                self.config.lift_duration_s,
                HandTransferPhase.TRANSFER,
            ),
            HandTransferPhase.TRANSFER: (
                self.config.transfer_duration_s,
                HandTransferPhase.HOVER,
            ),
            HandTransferPhase.HOVER: (
                self.config.hover_duration_s,
                HandTransferPhase.RELEASE,
            ),
            HandTransferPhase.RELEASE: (
                self.config.release_duration_s,
                HandTransferPhase.SETTLE,
            ),
        }
        if self.phase in durations:
            duration, next_phase = durations[self.phase]
            if self.phase in (
                HandTransferPhase.LIFT,
                HandTransferPhase.TRANSFER,
                HandTransferPhase.HOVER,
            ):
                self._grasp_loss_duration_s = (
                    0.0
                    if stable
                    else self._grasp_loss_duration_s + dt
                )
                if (
                    self._grasp_loss_duration_s
                    >= self.config.transfer_grasp_loss_confirm_s
                ):
                    self._fail("GRASP_LOST_DURING_TRANSFER")
                    return
            if self.phase_elapsed_s >= duration:
                self._set_phase(next_phase)
            return
        if self.phase is HandTransferPhase.SETTLE:
            if fruit_in_target and self.phase_elapsed_s >= (
                self.config.settle_duration_s
            ):
                self._set_phase(HandTransferPhase.SUCCESS)
            elif self.phase_elapsed_s >= 2.0:
                self._fail("RELEASE_OUTSIDE_TARGET")

    def _relative_speed(self, data: mujoco.MjData) -> float:
        fruit = np.zeros(6, dtype=np.float64)
        hand = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model,
            data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.fruit_body_id,
            fruit,
            0,
        )
        mujoco.mj_objectVelocity(
            self.model,
            data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.hand_body_id,
            hand,
            0,
        )
        return float(np.linalg.norm(fruit[3:] - hand[3:]))

    def _fruit_in_target(self, data: mujoco.MjData) -> bool:
        delta = (
            np.asarray(data.xpos[self.fruit_body_id], dtype=np.float64)
            - np.asarray(data.site_xpos[self.target_site_id], dtype=np.float64)
        )
        return bool(
            np.all(
                np.abs(delta)
                <= np.asarray(
                    self.config.target_half_extents_m,
                    dtype=np.float64,
                )
            )
        )

    def _set_phase(self, phase: HandTransferPhase) -> None:
        self.phase = phase
        self.phase_elapsed_s = 0.0
        self._grasp_loss_duration_s = 0.0

    def _fail(self, reason: str) -> None:
        self.failure_reason = reason
        self._set_phase(HandTransferPhase.FAILURE)

    def force_failure(self, reason: str) -> HandTransferTaskSnapshot:
        """Record an environment/supervisor hard failure without controls."""

        self._fail(str(reason))
        self._last_snapshot = replace(
            self._last_snapshot,
            phase=self.phase,
            phase_elapsed_s=0.0,
            failure_reason=self.failure_reason,
        )
        return self._last_snapshot

    def _require(self, obj: mujoco.mjtObj, name: str) -> int:
        result = mujoco.mj_name2id(self.model, obj, name)
        if result < 0:
            raise ValueError(f"required MuJoCo object missing: {name}")
        return int(result)
