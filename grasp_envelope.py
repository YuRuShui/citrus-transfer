"""Grasp geometry and drop detection for the Continue task rule."""

from __future__ import annotations

from value_records import immutable_record
from typing import Any

import mujoco
import numpy as np

from fruit_contact_analysis import FruitContactSnapshot
from fruit_virtual_mechanics import FruitVirtualMechanicsSnapshot
from hand_transfer_task import (
    HandTransferPhase,
    HandTransferTaskConfig,
    HandTransferTaskEvaluator,
    HandTransferTaskSnapshot,
)


ENVELOPE_TASK_TYPE = "grasp_envelope"
RECOVERY_CONFIRM_S = 0.30
RECOVERY_MAX_S = 2.0
RECOVERY_TRIGGER_S = 0.15
RECOVERY_EXHAUSTED = "GRASP_RECOVERY_EXHAUSTED"


@immutable_record
class GraspEnvelopeSnapshot:
    """Task status and geometric diagnostics unavailable to the policy."""

    base: HandTransferTaskSnapshot
    recovery_state: str
    recovery_event_count: int
    recovery_elapsed_s: float
    stable_confirmation_elapsed_s: float
    recovery_entry_phase: str
    recovery_exit_reason: str
    envelope_inside: bool
    envelope_outside_axes: tuple[int, ...]
    envelope_center_hand_m: tuple[float, float, float]
    envelope_lower_hand_m: tuple[float, float, float]
    envelope_upper_hand_m: tuple[float, float, float]
    envelope_fruit_support_m: tuple[float, float, float]
    envelope_hand_contact: bool
    envelope_consistency_failure: bool
    drop_subreason: str

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    def as_info(self) -> dict[str, Any]:
        result = self.base.as_info()
        result["grasp_envelope"] = {
            "task_version": ENVELOPE_TASK_TYPE,
            "state": self.recovery_state,
            "event_count": int(self.recovery_event_count),
            "elapsed_s": float(self.recovery_elapsed_s),
            "stable_confirmation_elapsed_s": float(
                self.stable_confirmation_elapsed_s
            ),
            "entry_phase": self.recovery_entry_phase,
            "exit_reason": self.recovery_exit_reason,
            "envelope_inside": bool(self.envelope_inside),
            "envelope_outside_axes": list(self.envelope_outside_axes),
            "envelope_center_hand_m": list(self.envelope_center_hand_m),
            "envelope_lower_hand_m": list(self.envelope_lower_hand_m),
            "envelope_upper_hand_m": list(self.envelope_upper_hand_m),
            "envelope_fruit_support_m": list(self.envelope_fruit_support_m),
            "envelope_hand_contact": bool(self.envelope_hand_contact),
            "envelope_consistency_failure": bool(
                self.envelope_consistency_failure
            ),
            "drop_subreason": self.drop_subreason,
            "recovery_trigger_s": RECOVERY_TRIGGER_S,
            "recovery_confirm_s": RECOVERY_CONFIRM_S,
            "recovery_max_s": RECOVERY_MAX_S,
        }
        return result


class GraspEnvelopeEvaluator(HandTransferTaskEvaluator):
    """Track fruit position relative to a conservative hand envelope."""

    def __init__(
        self,
        model: mujoco.MjModel,
        config: HandTransferTaskConfig | None = None,
        *,
        envelope_bounds_m: tuple[tuple[float, float], ...],
    ) -> None:
        bounds = np.asarray(envelope_bounds_m, dtype=np.float64)
        if bounds.shape != (3, 2) or not np.all(np.isfinite(bounds)):
            raise ValueError("Grasp envelope bounds must have shape (3,2)")
        if np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("Grasp envelope lower bounds must precede upper bounds")
        self._envelope_bounds_m = bounds
        self._fruit_geom_id = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "orange_outer")
        )
        self._fruit_body_id = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "orange")
        )
        self._grasp_site_id = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "RH56_grasp_reference")
        )
        self._hand_body_id = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "RH56_hand")
        )
        if min(
            self._fruit_geom_id,
            self._fruit_body_id,
            self._grasp_site_id,
            self._hand_body_id,
        ) < 0:
            raise ValueError("The grasp envelope requires orange_outer, orange, grasp reference and RH56_hand")
        super().__init__(model, config=config)

    def reset(self):  # type: ignore[override]
        base = super().reset()
        self._recovery_active = False
        self._recovery_elapsed_s = 0.0
        self._stable_confirmation_elapsed_s = 0.0
        self._recovery_event_count = 0
        self._recovery_entry_phase = ""
        self._recovery_exit_reason = ""
        self._drop_subreason = ""
        self._envelope_inside = True
        self._envelope_outside_axes: tuple[int, ...] = ()
        self._envelope_consistency_failure = False
        self._current_envelope: dict[str, Any] = {
            "inside": True,
            "outside_axes": (),
            "hand_contact": False,
            "consistency_failure": False,
            "center_hand_m": (0.0, 0.0, 0.0),
            "lower_hand_m": tuple(float(x) for x in self._envelope_bounds_m[:, 0]),
            "upper_hand_m": tuple(float(x) for x in self._envelope_bounds_m[:, 1]),
            "fruit_support_m": (0.0, 0.0, 0.0),
        }
        return self._wrap_snapshot(base)

    def _wrap_snapshot(self, base: HandTransferTaskSnapshot) -> GraspEnvelopeSnapshot:
        return GraspEnvelopeSnapshot(
            base=base,
            recovery_state=(
                "recovery_stable_confirming"
                if self._recovery_active and self._stable_confirmation_elapsed_s > 0.0
                else "grasp_recovery"
                if self._recovery_active
                else "normal"
            ),
            recovery_event_count=int(self._recovery_event_count),
            recovery_elapsed_s=float(self._recovery_elapsed_s),
            stable_confirmation_elapsed_s=float(self._stable_confirmation_elapsed_s),
            recovery_entry_phase=self._recovery_entry_phase,
            recovery_exit_reason=self._recovery_exit_reason,
            envelope_inside=bool(self._envelope_inside),
            envelope_outside_axes=self._envelope_outside_axes,
            envelope_center_hand_m=tuple(
                float(x) for x in self._current_envelope["center_hand_m"]
            ),
            envelope_lower_hand_m=tuple(
                float(x) for x in self._current_envelope["lower_hand_m"]
            ),
            envelope_upper_hand_m=tuple(
                float(x) for x in self._current_envelope["upper_hand_m"]
            ),
            envelope_fruit_support_m=tuple(
                float(x) for x in self._current_envelope["fruit_support_m"]
            ),
            envelope_hand_contact=bool(self._current_envelope["hand_contact"]),
            envelope_consistency_failure=bool(self._envelope_consistency_failure),
            drop_subreason=self._drop_subreason,
        )

    def force_failure(self, reason: str) -> GraspEnvelopeSnapshot:  # type: ignore[override]
        return self._wrap_snapshot(super().force_failure(reason))

    def update(
        self,
        data: mujoco.MjData,
        contact: FruitContactSnapshot,
        mechanics: FruitVirtualMechanicsSnapshot,
        *,
        support_active: bool,
        dt_s: float,
    ) -> GraspEnvelopeSnapshot:  # type: ignore[override]
        self._current_contact = contact
        self._current_envelope = self._compute_envelope_state(data, contact)
        self._envelope_inside = bool(self._current_envelope["inside"])
        self._envelope_outside_axes = tuple(self._current_envelope["outside_axes"])
        self._envelope_consistency_failure = bool(
            self._current_envelope["consistency_failure"]
        )
        base = super().update(
            data,
            contact,
            mechanics,
            support_active=support_active,
            dt_s=dt_s,
        )
        return self._wrap_snapshot(base)

    def _compute_envelope_state(
        self,
        data: mujoco.MjData,
        contact: FruitContactSnapshot,
    ) -> dict[str, Any]:
        hand_rotation = np.asarray(data.xmat[self._hand_body_id], dtype=np.float64).reshape(3, 3)
        fruit_position = np.asarray(data.xpos[self._fruit_body_id], dtype=np.float64)
        grasp_position = np.asarray(data.site_xpos[self._grasp_site_id], dtype=np.float64)
        center = hand_rotation.T @ (fruit_position - grasp_position)
        fruit_rotation = np.asarray(data.xmat[self._fruit_body_id], dtype=np.float64).reshape(3, 3)
        relative_rotation = hand_rotation.T @ fruit_rotation
        radii = np.asarray(self.model.geom_size[self._fruit_geom_id], dtype=np.float64)
        support = np.sqrt(np.sum((relative_rotation * radii[None, :]) ** 2, axis=1))
        lower = self._envelope_bounds_m[:, 0] - support
        upper = self._envelope_bounds_m[:, 1] + support
        outside = np.flatnonzero((center < lower) | (center > upper)).astype(int)
        hand_contact = any(
            item.counterpart_category in {"rh56_finger", "rh56_palm"}
            for item in contact.contacts
        )
        outside_without_contact = bool(outside.size and not hand_contact)
        consistency_failure = bool(outside.size and hand_contact)
        return {
            "inside": not bool(outside.size),
            "outside_axes": tuple(int(x) for x in outside.tolist()),
            "hand_contact": hand_contact,
            "outside_without_contact": outside_without_contact,
            "consistency_failure": consistency_failure,
            "center_hand_m": tuple(float(x) for x in center),
            "lower_hand_m": tuple(float(x) for x in lower),
            "upper_hand_m": tuple(float(x) for x in upper),
            "fruit_support_m": tuple(float(x) for x in support),
        }


    def _exit_recovery(self, reason: str) -> None:
        self._recovery_active = False
        self._stable_confirmation_elapsed_s = 0.0
        self._recovery_exit_reason = str(reason)
        self._grasp_loss_duration_s = 0.0

    def _set_phase(self, phase: HandTransferPhase) -> None:
        super()._set_phase(phase)
        if phase is HandTransferPhase.RELEASE and self._recovery_active:
            self._exit_recovery("release_reached_without_stable_regrasp")


    def _fail(self, reason: str) -> None:
        if reason == "FRUIT_DROPPED" and not self._drop_subreason:
            self._drop_subreason = "height"
        super()._fail(reason)
