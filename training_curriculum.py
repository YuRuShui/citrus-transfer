"""Apply the four-stage training curriculum at episode reset."""

from __future__ import annotations

import json
from value_records import immutable_record
from pathlib import Path
from typing import Any

import numpy as np
from gymnasium import Env, Wrapper

from curriculum_options import (
    DOMAIN_CODES,
    PROTECTED_OPTIONS_KEYS,
    _random_rotation_quat,
    _rng,
    _uniform_single,
)


ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "docs" / "training_config.json"
PROTOCOL_VERSION = "training_config"
TOTAL_TIMESTEPS = 1_048_576
STAGE_TIMESTEPS = 262_144


def _load_protocol() -> dict[str, Any]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError("Unexpected training curriculum configuration")
    return protocol


@immutable_record
class Stage:
    stage_index: int
    start_step: int
    end_step: int
    friction_range: tuple[float, float] | None = None
    transfer_amplitude_range: tuple[float, float] | None = None
    transfer_frequency_range: tuple[float, float] | None = None
    pose_translation_per_axis_m: tuple[float, float] | None = None
    pose_rotation_angle_deg: tuple[float, float] | None = None


def _stages() -> tuple[Stage, ...]:
    raw = _load_protocol()["curriculum"]["stages"]
    result: list[Stage] = []
    for name in ("S1", "S2", "S3", "S4"):
        item = raw[name]
        disturbance = item.get("transfer_disturbance") or {}
        pose = item.get("pose_error") or {}
        result.append(Stage(
            stage_index=int(item["stage_index"]),
            start_step=int(item["start_step"]),
            end_step=int(item["end_step"]),
            friction_range=tuple(map(float, item["friction_range"]))
            if "friction_range" in item else None,
            transfer_amplitude_range=tuple(map(float, disturbance["amplitude_range"]))
            if disturbance else None,
            transfer_frequency_range=tuple(map(float, disturbance["frequency_range"]))
            if disturbance else None,
            pose_translation_per_axis_m=tuple(map(float, pose["translation_per_axis_m"]))
            if pose else None,
            pose_rotation_angle_deg=tuple(map(float, pose["rotation_angle_deg"]))
            if pose else None,
        ))
    if result[-1].end_step != TOTAL_TIMESTEPS:
        raise RuntimeError("Training curriculum does not cover the formal budget")
    if any(stage.end_step - stage.start_step != STAGE_TIMESTEPS for stage in result):
        raise RuntimeError("Training curriculum stages are not equal-budget")
    return tuple(result)


def stage_for_episode_reset(total_env_steps: int) -> int:
    for stage in _stages():
        if int(total_env_steps) < stage.end_step:
            return stage.stage_index
    return 3


def curriculum_options(seed: int, stage_index: int, episode_index: int) -> dict[str, object]:
    stages = _stages()
    if not 0 <= int(stage_index) < len(stages):
        raise ValueError("Training stage index out of range")
    if int(episode_index) < 0:
        raise ValueError("Training episode index must be non-negative")
    stage = stages[stage_index]
    options: dict[str, object] = {
        "friction_scale_override": 1.0,
        "transfer_disturbance": {"amplitude_rad": 0.0, "frequency_hz": 0.0},
        "pose_offset_m": (0.0, 0.0, 0.0),
        "pose_offset_quat_wxyz": (1.0, 0.0, 0.0, 0.0),
    }
    if stage.friction_range is not None:
        options["friction_scale_override"] = _uniform_single(
            _rng(seed, stage_index, episode_index, DOMAIN_CODES["friction"]),
            *stage.friction_range,
        )
    if stage.transfer_amplitude_range is not None:
        options["transfer_disturbance"] = {
            "amplitude_rad": _uniform_single(
                _rng(seed, stage_index, episode_index, DOMAIN_CODES["transfer_amplitude"]),
                *stage.transfer_amplitude_range,
            ),
            "frequency_hz": _uniform_single(
                _rng(seed, stage_index, episode_index, DOMAIN_CODES["transfer_frequency"]),
                *stage.transfer_frequency_range,
            ),
        }
    if stage.pose_translation_per_axis_m is not None:
        rng = _rng(seed, stage_index, episode_index, DOMAIN_CODES["pose_translation"])
        options["pose_offset_m"] = tuple(
            _uniform_single(rng, *stage.pose_translation_per_axis_m) for _ in range(3)
        )
    if stage.pose_rotation_angle_deg is not None:
        angle = _uniform_single(
            _rng(seed, stage_index, episode_index, DOMAIN_CODES["pose_angle"]),
            *stage.pose_rotation_angle_deg,
        )
        options["pose_offset_quat_wxyz"] = _random_rotation_quat(
            _rng(seed, stage_index, episode_index, DOMAIN_CODES["pose_axis"]),
            (angle, angle),
        )
    return options


class TrainingCurriculum(Wrapper):
    """Apply the specified S1--S4 options at each synthetic training reset."""

    def __init__(self, env: Env, training_seed: int):
        super().__init__(env)
        self.training_seed = int(training_seed)
        self.total_env_steps = 0
        self.episode_index = 0
        self.seeded = False
        self.episode_stage: int | None = None
        self.stage_target_start = 0
        self.stage_target_end = STAGE_TIMESTEPS
        self.stage_step_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        self.stage_episode_counts = {0: 0, 1: 0, 2: 0, 3: 0}

    def reset(self, **kwargs: Any):
        if not self.seeded:
            kwargs.setdefault("seed", self.training_seed)
            self.seeded = True
        else:
            kwargs.pop("seed", None)
        stage_index = stage_for_episode_reset(self.total_env_steps)
        stage = _stages()[stage_index]
        self.episode_stage = stage_index
        self.stage_target_start = stage.start_step
        self.stage_target_end = stage.end_step
        options = curriculum_options(self.training_seed, stage_index, self.episode_index)
        existing = kwargs.pop("options", None) or {}
        if not isinstance(existing, dict):
            raise TypeError("Training reset options must be a mapping")
        for key in PROTECTED_OPTIONS_KEYS:
            if key in existing:
                raise RuntimeError(f"cannot override curriculum option: {key}")
        kwargs["options"] = {**existing, **options}
        observation, info = self.env.reset(**kwargs)
        info = dict(info)
        info.update({
            "curriculum_protocol": PROTOCOL_VERSION,
            "curriculum_stage": f"S{stage_index + 1}",
            "curriculum_stage_index": stage_index,
            "curriculum_episode_index": self.episode_index,
            "curriculum_total_env_steps": self.total_env_steps,
            "curriculum_stage_target_start": self.stage_target_start,
            "curriculum_stage_target_end": self.stage_target_end,
        })
        self.stage_episode_counts[stage_index] += 1
        return observation, info

    def step(self, action: np.ndarray):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.total_env_steps += 1
        if self.episode_stage is not None:
            self.stage_step_counts[self.episode_stage] += 1
        info = dict(info)
        info.update({
            "curriculum_protocol": PROTOCOL_VERSION,
            "curriculum_stage": f"S{(self.episode_stage or 0) + 1}",
            "curriculum_stage_index": self.episode_stage,
            "curriculum_total_env_steps": self.total_env_steps,
        })
        if terminated or truncated:
            self.episode_index += 1
        return observation, reward, terminated, truncated, info
