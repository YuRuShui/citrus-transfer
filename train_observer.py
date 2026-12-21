"""Collect synthetic observations and fit the mechanics ensemble.

No command is executed on import.  Collection uses only the synthetic train
domain.  Privileged mechanics values are written as fit/calibration targets
and never enter runtime policy features.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from baseline_config import PerturbationProfile
from simulation_runtime import make_transfer_env, validate_transfer_reset
from hand_transfer_baselines import baseline_action
from observer_targets import (
    OBSERVATION_FEATURE_NAMES,
    observation_features,
    privileged_targets,
)
from online_mechanics_observer import (
    ENSEMBLE_SEEDS,
    HIDDEN_DIM,
    INPUT_DIM,
    MODEL_VERSION,
    MechanicsObserverNet,
)
from paper_paths import OBSERVER_WORKDIR, file_id


ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "docs" / "observer_training_config.json"

OUTPUT_ROOT = OBSERVER_WORKDIR / "fit"
DT_S = 0.05
ROLE_EPISODES = {"fit": 576, "calibration": 144}
ROLE_SEEDS = {"fit": 4_100_000, "calibration": 4_200_000}
CONTROLLERS = ("FFC", "fixed_close")
PROFILES = {
    "nominal": PerturbationProfile(name="nominal"),
    "friction_low": PerturbationProfile(
        name="friction_low", friction_scale_override=0.5
    ),
    "friction_high": PerturbationProfile(
        name="friction_high", friction_scale_override=2.0
    ),
    "transfer_jerk": PerturbationProfile(
        name="transfer_jerk", transfer_disturbance=True
    ),
}
MAX_STEPS = 400
MAX_EPOCHS = 40
BATCH_SIZE = 2048


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_protocol() -> dict[str, Any]:
    value = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if value.get("protocol_version") != "observer_training_config":
        raise RuntimeError("Burgers protocol version mismatch")
    observer = value.get("online_observer", {})
    if observer.get("model_version") != MODEL_VERSION:
        raise RuntimeError("Burgers observer protocol mismatch")
    if observer.get("reuse_existing_manifest") is not False:
        raise RuntimeError("Observer fitting requires a new ensemble manifest")
    return value


def _dataset_path(role: str) -> Path:
    if role not in ROLE_EPISODES:
        raise ValueError(f"unknown observer role: {role}")
    return OUTPUT_ROOT / "data" / f"{role}.npz"


def collect(role: str) -> None:
    """Collect one new synthetic observer role; never overwrite a dataset."""

    _load_protocol()
    path = _dataset_path(role)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite observer dataset: {path}")
    features: list[np.ndarray] = []
    loads: list[float] = []
    loaded: list[float] = []
    axiality: list[float] = []
    episode_ids: list[int] = []
    env = make_transfer_env("train")
    try:
        count = ROLE_EPISODES[role]
        for episode_index in range(count):
            profile_names = tuple(PROFILES)
            profile_name = profile_names[episode_index % len(profile_names)]
            controller = CONTROLLERS[(episode_index // len(profile_names)) % 2]
            options = PROFILES[profile_name].to_options_dict()
            observation, info = env.reset(
                seed=ROLE_SEEDS[role] if episode_index == 0 else None,
                options=options,
            )
            validate_transfer_reset(info, "train")
            for step in range(MAX_STEPS):
                action = baseline_action(observation, step, controller)
                observation, _, terminated, truncated, info = env.step(action)
                target = privileged_targets(info)
                features.append(observation_features(observation).astype(np.float32))
                loads.append(target["burgers_load_force_N"])
                loaded.append(target["loaded"])
                axiality.append(target["force_weighted_axiality"])
                episode_ids.append(episode_index)
                if terminated or truncated:
                    break
    finally:
        env.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(
        temporary,
        features=np.asarray(features, dtype=np.float32),
        load_force_N=np.asarray(loads, dtype=np.float32),
        loaded=np.asarray(loaded, dtype=np.float32),
        axiality=np.asarray(axiality, dtype=np.float32),
        episode_id=np.asarray(episode_ids, dtype=np.int32),
        feature_names=np.asarray(OBSERVATION_FEATURE_NAMES),
    )
    os.replace(temporary, path)


def _read_dataset(role: str) -> dict[str, np.ndarray]:
    path = _dataset_path(role)
    if not path.is_file():
        raise RuntimeError(f"observer dataset is absent: {path}")
    with np.load(path, allow_pickle=False) as data:
        result = {name: data[name].copy() for name in data.files}
    features = result["features"]
    if features.ndim != 2 or features.shape[1] != INPUT_DIM:
        raise RuntimeError(f"invalid observer feature matrix: {path}")
    size = features.shape[0]
    for name in ("load_force_N", "loaded", "axiality", "episode_id"):
        if result[name].shape != (size,):
            raise RuntimeError(f"invalid observer target {name}: {path}")
    if not np.all(np.isfinite(features)):
        raise RuntimeError(f"non-finite observer features: {path}")
    if np.any(result["load_force_N"] < 0.0):
        raise RuntimeError(f"negative observer load target: {path}")
    if not np.array_equal(
        result["loaded"], (result["load_force_N"] > 0.0).astype(np.float32)
    ):
        raise RuntimeError(f"observer loaded target mismatch: {path}")
    return result


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _predict_arrays(
    model: MechanicsObserverNet, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    probability, conditional, axiality = model(x)
    return probability, probability * conditional, axiality


def fit_ensemble() -> None:
    """Fit five observer models and atomically write their ensemble manifest."""

    protocol = _load_protocol()
    fit = _read_dataset("fit")
    calibration = _read_dataset("calibration")
    model_dir = OUTPUT_ROOT / "models"
    if model_dir.exists():
        raise FileExistsError(f"refusing to overwrite observer models: {model_dir}")
    model_dir.mkdir(parents=True, exist_ok=False)
    mean = fit["features"].mean(axis=0).astype(np.float32)
    scale = fit["features"].std(axis=0).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    x = torch.as_tensor((fit["features"] - mean) / scale, dtype=torch.float32)
    y_force = torch.as_tensor(fit["load_force_N"], dtype=torch.float32)
    y_loaded = torch.as_tensor(fit["loaded"], dtype=torch.float32)
    y_axiality = torch.as_tensor(fit["axiality"], dtype=torch.float32)
    members: list[dict[str, Any]] = []
    calibration_predictions: list[np.ndarray] = []
    cal_x = torch.as_tensor(
        (calibration["features"] - mean) / scale, dtype=torch.float32
    )
    for seed in ENSEMBLE_SEEDS:
        _seed_everything(seed)
        model = MechanicsObserverNet()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
        generator = torch.Generator().manual_seed(seed)
        for _epoch in range(MAX_EPOCHS):
            order = torch.randperm(len(x), generator=generator)
            model.train()
            for start in range(0, len(x), BATCH_SIZE):
                index = order[start:start + BATCH_SIZE]
                probability, predicted_force, predicted_axiality = _predict_arrays(
                    model, x[index]
                )
                loaded_mask = y_loaded[index] > 0.5
                loaded_loss = nn.functional.binary_cross_entropy(
                    probability, y_loaded[index]
                )
                if bool(torch.any(loaded_mask)):
                    force_loss = nn.functional.smooth_l1_loss(
                        predicted_force[loaded_mask] / 45.0,
                        y_force[index][loaded_mask] / 45.0,
                        beta=0.05,
                    )
                    axiality_loss = nn.functional.smooth_l1_loss(
                        predicted_axiality[loaded_mask],
                        y_axiality[index][loaded_mask],
                    )
                else:
                    force_loss = predicted_force.sum() * 0.0
                    axiality_loss = predicted_axiality.sum() * 0.0
                loss = loaded_loss + 4.0 * force_loss + 0.25 * axiality_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            calibration_predictions.append(
                _predict_arrays(model, cal_x)[1].cpu().numpy()
            )
        member_path = model_dir / f"member_seed{seed}.pt"
        torch.save(model.state_dict(), member_path)
        members.append({
            "seed": seed,
            "file": member_path.name,
            "sha256": file_id(member_path),
        })
    ensemble_force = np.mean(np.stack(calibration_predictions), axis=0)
    loaded_mask = calibration["loaded"] > 0.5
    residual = calibration["load_force_N"][loaded_mask] - ensemble_force[loaded_mask]
    residual_q99 = float(max(0.0, np.quantile(residual, 0.99))) if residual.size else 0.0
    manifest = {
        "model_version": MODEL_VERSION,
        "protocol_version": protocol["protocol_version"],
        "force_target": "burgers_load_force_N",
        "force_semantics": {
            "nonnegative": True,
            "lower_dead_zone": False,
            "upper_force_cap_N": None,
            "zero_gate_source": "policy_visible_hand_force_gf",
            "loaded_target": "burgers_load_force_N > 0",
            "conditional_force_head": "softplus_unbounded",
        },
        "axiality_supervision": "loaded_steps_only",
        "feature_source": "policy_observation_only",
        "feature_names": list(OBSERVATION_FEATURE_NAMES),
        "feature_mean": mean.tolist(),
        "feature_scale": scale.tolist(),
        "zero_evidence_epsilon_gf": 0.0,
        "calibration_force_residual_q99_N": residual_q99,
        "material_parameter_force_range_N": [5.0, 45.0],
        "drive_force_cap_N": None,
        "members": members,
        "data": {
            role: {
                "path": f"../data/{role}.npz",
                "episodes": ROLE_EPISODES[role],
            }
            for role in ROLE_EPISODES
        },
    }
    manifest_path = model_dir / "ensemble_manifest.json"
    _atomic_json(manifest_path, manifest)
    _atomic_json(model_dir / "observer_status.json", {
        "status": "FITTED_MECHANICS_OBSERVER",
        "model_version": MODEL_VERSION,
    })


def _fit_complete(model_dir: Path) -> bool:
    """Identify a completed fit by its status record across workspace editions."""
    for path in model_dir.glob("*.json"):
        if path.name == "ensemble_manifest.json":
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            continue
        if record == {"status": "FITTED_MECHANICS_OBSERVER", "model_version": MODEL_VERSION}:
            return True
    return False


def status() -> dict[str, Any]:
    result: dict[str, Any] = {
        "protocol": PROTOCOL_PATH.is_file(),
        "fit_data": _dataset_path("fit").is_file(),
        "calibration_data": _dataset_path("calibration").is_file(),
        "observer_manifest": (OUTPUT_ROOT / "models/ensemble_manifest.json").is_file(),
        "observer_fit_complete": _fit_complete(OUTPUT_ROOT / "models"),
        "calibrated_manifest": (OBSERVER_WORKDIR / "calibrated/models/ensemble_manifest.json").is_file(),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic data and fit the mechanics observer.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--collect", choices=tuple(ROLE_EPISODES), help="Collect one synthetic data split")
    modes.add_argument("--fit", action="store_true", help="Fit all five observer members")
    modes.add_argument("--status", action="store_true", help="Check the local observer workspace")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect)
    elif args.fit:
        fit_ensemble()
    else:
        print(json.dumps(status(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
