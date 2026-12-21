"""Apply eight fixed evaluation profiles to user-supplied fruit parameters."""

import csv
import json
from pathlib import Path

import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.utils import check_for_correct_spaces

from method_registry import make_method_env, registry_by_method
from hand_transfer_baselines import baseline_action
from hand_transfer_randomization import HandTransferDomainRandomizer, HandTransferRandomizationConfig
from paper_paths import OBSERVER_MODEL_DIR, ROOT, seed_from_bytes
from recurrent_policy import RecurrentPolicyRunner
from evaluation.rules import TransferEvaluationTask
from training_curriculum import curriculum_options

FRUIT_FIELDS = ("mass_g", "axial_diameter_mm", "radial_diameter_mm")
PROFILE_ORDER = tuple(f"P{i}" for i in range(1, 9))
SEED_TAGS = {"P2": "nominal", "P6": "friction_low", "P7": "friction_high", "P8": "transfer_jerk"}

# These fixed byte sequences identify the two random streams in the published
# condition generator. Changing even one byte changes every corresponding draw.
_ENVIRONMENT_DOMAIN = bytes.fromhex(
    "627572676572735f76325f706f6f6c34385f636f6e6669726d6174696f6e5f7631"
)
_CURRICULUM_DOMAIN = bytes.fromhex(
    "636f6e74696e7565385f6e65775f70726f66696c655f636f75727365"
).decode("ascii")


def read_fruit(path: Path) -> list[dict]:
    """Each CSV row gives an ID, one positive triplet and an optional split."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [
            {
                "sample_id": int(row["sample_id"]),
                "split": row.get("split") or "validation",
                **{key: float(row[key]) for key in FRUIT_FIELDS},
            }
            for row in csv.DictReader(handle)
        ]
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Supply at least one row and unique sample_id values")
    for row in rows:
        if row["split"] not in ("validation", "test"):
            raise ValueError("split must be validation or test")
        if not 0 <= row["sample_id"] < 1_000_000:
            raise ValueError("sample_id must be below the synthetic ID range")
        if not all(0 < row[key] < float("inf") for key in FRUIT_FIELDS):
            raise ValueError("Fruit mass and diameters must be finite and positive")
    return rows


def condition(row: dict, paper_profile: str, realization: int = 0) -> tuple[int, dict]:
    """Recreate the paper condition streams for any input ID and split."""
    profile = paper_profile
    if profile not in PROFILE_ORDER:
        raise ValueError(f"Invalid paper profile: {profile}")
    split, sample = row["split"], row["sample_id"]
    tag = SEED_TAGS.get(profile, "nominal")
    suffix = f"|{split}|{tag}|sample_{sample:04d}|realization_{realization}"
    key = _ENVIRONMENT_DOMAIN + suffix.encode("utf-8")
    seed = seed_from_bytes(key) or 1
    options = {"sample_id": sample}
    if profile in ("P6", "P7"):
        options["friction_scale_override"] = 0.5 if profile == "P6" else 2.0
    elif profile == "P8":
        options["transfer_disturbance"] = {"amplitude_rad": 0.02, "frequency_hz": 2.0}
    elif profile not in SEED_TAGS:
        encoded = json.dumps({
            "domain": _CURRICULUM_DOMAIN, "split": split,
            "sample": sample, "realization": realization,
        }, sort_keys=True, separators=(",", ":")) + "\n"
        course_seed = seed_from_bytes(encoded.encode())
        options.update(curriculum_options(course_seed, 3, 0))
        if profile in ("P5", "P1"):
            options["transfer_disturbance"] = {"amplitude_rad": 0.0, "frequency_hz": 0.0}
        if profile in ("P1", "P3"):
            options["pose_offset_m"] = (0.0, 0.0, 0.0)
            options["pose_offset_quat_wxyz"] = (1.0, 0.0, 0.0, 0.0)
        if profile == "P1":
            options["friction_scale_override"] = 1.0
        # Use the sampled initial orientation for the curriculum-based profiles.
        subseeds = np.random.default_rng(seed).integers(0, 2**31, size=3, dtype=np.int64)
        randomizer = object.__new__(HandTransferDomainRandomizer)
        randomizer.config = HandTransferRandomizationConfig()
        options["fruit_quaternion_override_wxyz"] = tuple(
            randomizer._uniform_quaternion(np.random.default_rng(int(subseeds[1])))
        )
    return seed, options


class DecisionRecorder(TransferEvaluationTask):
    """Observe the first terminal transition without changing the task."""

    def reset(self):
        self.decision = None
        self.step_time = None
        self.step_shape = None
        return super().reset()

    def update(self, data, contact, mechanics, **kwargs):
        before = self.phase.name
        self.step_time = float(data.time)
        self.step_shape = float(mechanics.irreversible_displacement_mm)
        result = super().update(data, contact, mechanics, **kwargs)
        if self.decision is None and result.phase.name in ("SUCCESS", "FAILURE"):
            self.decision = (self.step_time, self.step_shape, before)
        return result

    def force_failure(self, reason):
        before = self.phase.name
        result = super().force_failure(reason)
        if self.decision is None and self.step_time is not None:
            self.decision = (self.step_time, self.step_shape, before)
        return result


def evaluate(method: str, rows: list[dict], profiles: list[str], checkpoint: Path | None,
             mesh_dir: Path | None, device: str, observer_dir: Path | None) -> list[dict]:
    spec = registry_by_method()[method]
    ffc = method == "FFC"
    if ffc != (checkpoint is None):
        raise ValueError("Supply one policy ZIP for a learning method. FFC takes no model.")
    bounds = json.loads((ROOT / "docs/evaluation_envelope.json").read_text())["bounds_m"]
    results = []
    for split in sorted({row["split"] for row in rows}):
        env = make_method_env(method, split, mesh_dir=mesh_dir,
                              observer_model_dir=observer_dir or OBSERVER_MODEL_DIR,
                              observer_device=device)
        try:
            raw = env.unwrapped
            subset = [row for row in rows if row["split"] == split]
            setattr(raw.randomizer.hybrid_dataset, f"{split}_rows", subset)
            task = DecisionRecorder(raw.sim.model, raw.task_evaluator.config, bounds, "Continue")
            raw.task_evaluator = task
            raw._task_state = task.reset()
            if not ffc:
                cls = RecurrentPPO if spec.recurrent else PPO
                model = cls.load(checkpoint, device=device)
                check_for_correct_spaces(env, model.observation_space, model.action_space)
            for profile in profiles:
                for row in subset:
                    seed, options = condition(row, profile)
                    observation, _ = env.reset(seed=seed, options=options)
                    runner = RecurrentPolicyRunner(model) if spec.recurrent else None
                    for step in range(400):
                        if ffc:
                            action = baseline_action(observation, step, "FFC")
                        elif runner:
                            action = runner.predict(observation, deterministic=True)
                        else:
                            action, _ = model.predict(observation, deterministic=True)
                        observation, reward, terminated, truncated, _ = env.step(action)
                        if raw.sim.physics_step_failed or not np.isfinite(reward):
                            raise RuntimeError("Physics failure. This episode has no valid metrics.")
                        if terminated or truncated:
                            break
                    else:
                        raise RuntimeError("Episode did not terminate or truncate within 400 steps")
                    end = float(raw.sim.data.time)
                    final_shape = float(raw._mechanics.irreversible_displacement_mm)
                    decision_time, decision_shape, terminal_phase = task.decision or (
                        end, final_shape, raw._task_state.phase.name
                    )
                    success = not truncated and raw._task_state.phase.name == "SUCCESS"
                    results.append({
                        "method_id": method, "paper_profile": profile,

                        "sample_id": row["sample_id"], "split": split,
                        "evaluation_seed": seed, "success": success,
                        "terminal_phase": terminal_phase,
                        "terminal_reason": "TIMEOUT" if truncated else (
                            "SUCCESS" if success else raw._task_state.failure_reason
                        ),
                        "task_decision_time_s": decision_time,
                        "successful_completion_time_s": decision_time if success else None,
                        "episode_time_s": end, "final_irreversible_deformation_mm": final_shape,
                        "irreversible_deformation_at_decision_mm": decision_shape,
                    })
        finally:
            env.close()
    return results


def summarize(rows: list[dict]) -> dict:
    successful = [row for row in rows if row["success"]]
    return {
        "episodes": len(rows), "successes": len(successful),
        "success_rate_percent": 100.0 * len(successful) / len(rows),
        "mean_successful_completion_time_s": (
            float(np.mean([row["successful_completion_time_s"] for row in successful]))
            if successful else None
        ),
        "mean_successful_final_irreversible_deformation_mm": (
            float(np.mean([row["final_irreversible_deformation_mm"] for row in successful]))
            if successful else None
        ),
    }
