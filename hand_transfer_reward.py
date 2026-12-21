"""transfer_reward phase-potential + grasp-quality reward with incremental damage cost."""

from __future__ import annotations

from value_records import immutable_record

import numpy as np

from fruit_contact_analysis import FruitContactSnapshot
from fruit_virtual_mechanics import FruitVirtualMechanicsSnapshot
from hand_transfer_task import HandTransferPhase, HandTransferTaskSnapshot


@immutable_record
class HandTransferRewardConfig:
    reward_version: str = "transfer_reward"
    gamma: float = 0.99
    success_bonus: float = 10.0
    failure_penalty: float = 10.0
    damage_lambda: float = 1.0
    irreversible_damage_normalization_mm: float = 0.1
    grasp_quality_thumb_weight: float = 0.3
    grasp_quality_finger_weight: float = 0.3
    grasp_quality_force_weight: float = 0.2
    grasp_quality_opposition_weight: float = 0.2
    grasp_quality_finger_count_normalization: float = 5.0
    grasp_quality_force_normalization_N: float = 1.5
    grasp_quality_opposition_normalization: float = 0.12


class HandTransferRewardEvaluator:
    """Reward evaluator that never writes task state or controls."""

    _POTENTIAL = {
        HandTransferPhase.PREGRASP: 0.00,
        HandTransferPhase.SUPPORTED_GRASP_VERIFICATION: 0.15,
        HandTransferPhase.SUPPORT_REMOVAL: 0.30,
        HandTransferPhase.UNSUPPORTED_GRASP_VERIFICATION: 0.45,
        HandTransferPhase.LIFT: 0.65,
        HandTransferPhase.TRANSFER: 0.75,
        HandTransferPhase.HOVER: 0.85,
        HandTransferPhase.RELEASE: 0.90,
        HandTransferPhase.SETTLE: 0.95,
        HandTransferPhase.SUCCESS: 1.00,
        HandTransferPhase.FAILURE: 0.00,
    }
    _GRASP_PHASES = (
        HandTransferPhase.PREGRASP,
        HandTransferPhase.SUPPORTED_GRASP_VERIFICATION,
        HandTransferPhase.SUPPORT_REMOVAL,
        HandTransferPhase.UNSUPPORTED_GRASP_VERIFICATION,
        HandTransferPhase.LIFT,
        HandTransferPhase.TRANSFER,
        HandTransferPhase.HOVER,
    )

    def __init__(
        self, config: HandTransferRewardConfig | None = None
    ) -> None:
        self.config = config or HandTransferRewardConfig()
        self._previous_potential = 0.0
        self._previous_irreversible_displacement_mm = 0.0

    def reset(self, state: HandTransferTaskSnapshot) -> None:
        self._previous_potential = self._POTENTIAL[state.phase]
        self._previous_irreversible_displacement_mm = 0.0

    def _grasp_quality(
        self, state: HandTransferTaskSnapshot,
    ) -> tuple[float, dict[str, float]]:
        if state.phase not in self._GRASP_PHASES:
            empty = {
                "grasp_quality_thumb": 0.0,
                "grasp_quality_fingers": 0.0,
                "grasp_quality_force": 0.0,
                "grasp_quality_opposition": 0.0,
            }
            return 0.0, empty
        finger_ratio = np.clip(
            state.active_finger_count
            / self.config.grasp_quality_finger_count_normalization,
            0.0,
            1.0,
        )
        force_ratio = np.clip(
            state.total_finger_force_N
            / self.config.grasp_quality_force_normalization_N,
            0.0,
            1.0,
        )
        opposition_ratio = np.clip(
            state.opposition_ratio
            / self.config.grasp_quality_opposition_normalization,
            0.0,
            1.0,
        )
        quality_components = {
            "grasp_quality_thumb": self.config.grasp_quality_thumb_weight
            * float(state.thumb_active),
            "grasp_quality_fingers": self.config.grasp_quality_finger_weight
            * float(finger_ratio),
            "grasp_quality_force": self.config.grasp_quality_force_weight
            * float(force_ratio),
            "grasp_quality_opposition": self.config.grasp_quality_opposition_weight
            * float(opposition_ratio),
        }
        return float(sum(quality_components.values())), quality_components

    def evaluate(
        self,
        state: HandTransferTaskSnapshot,
        contact: FruitContactSnapshot,
        mechanics: FruitVirtualMechanicsSnapshot,
        action: np.ndarray,
        previous_action: np.ndarray,
    ) -> tuple[float, dict[str, float]]:
        phase_potential = self._POTENTIAL[state.phase]
        grasp_quality, grasp_components = self._grasp_quality(state)
        total_potential = phase_potential + grasp_quality
        progress = (
            self.config.gamma * total_potential - self._previous_potential
        )
        self._previous_potential = total_potential

        terminal = 0.0
        if state.phase is HandTransferPhase.SUCCESS:
            terminal = self.config.success_bonus
        elif state.phase is HandTransferPhase.FAILURE:
            terminal = -self.config.failure_penalty

        task_reward = float(progress + terminal)

        current_irr = mechanics.irreversible_displacement_mm
        irr_increment = max(0.0, current_irr - self._previous_irreversible_displacement_mm)
        self._previous_irreversible_displacement_mm = current_irr
        damage_increment = float(
            irr_increment / self.config.irreversible_damage_normalization_mm
        )
        learning_reward = task_reward - self.config.damage_lambda * damage_increment

        components = {
            "phase_progress": float(progress),
            "grasp_quality": float(grasp_quality),
            "terminal": float(terminal),
            "task_reward": task_reward,
            "damage_increment": damage_increment,
            "damage_lambda": float(self.config.damage_lambda),
            "learning_reward": learning_reward,
        }
        components.update(grasp_components)
        return learning_reward, components
