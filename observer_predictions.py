from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
import torch
from online_mechanics_observer import ENSEMBLE_SEEDS, MechanicsObserverNet
from observer_targets import integrate_irreversible
from train_observer import DT_S, OUTPUT_ROOT
from paper_paths import OBSERVER_MODEL_DIR

def _dataset_path(role: str) -> Path:
    return OUTPUT_ROOT / "data" / f"{role}.npz"

def _read_dataset(role: str) -> dict[str, np.ndarray]:
    path = _dataset_path(role)
    with np.load(path, allow_pickle=False) as data:
        result = {name: data[name].copy() for name in data.files}
    size = len(result["load_force_N"])
    if result["features"].shape[0] != size:
        raise RuntimeError(f"dataset row mismatch: {path}")
    if not np.all(np.isfinite(result["features"])):
        raise RuntimeError(f"non-finite observer features: {path}")
    force = result["load_force_N"].astype(np.float64)
    loaded = result["loaded"].astype(np.float64)
    if np.any(force < 0.0) or not np.array_equal(loaded, (force > 0.0)):
        raise RuntimeError(f"invalid Burgers force/loaded targets: {path}")
    return result

def _observable_loaded(features: np.ndarray) -> np.ndarray:
    # The first six flattened policy-observation features are hand_force_gf.
    return np.any(np.abs(features[:, :6]) > 0.0, axis=1)

def _member_predictions(
    data: dict[str, np.ndarray],
    manifest: dict[str, Any],
    *,
    model_dir: Path = OBSERVER_MODEL_DIR,
    apply_observable_zero: bool = True,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    mean = np.asarray(manifest["feature_mean"], dtype=np.float32)
    scale = np.asarray(manifest["feature_scale"], dtype=np.float32)
    normalized = (data["features"].astype(np.float32) - mean) / scale
    batches: list[list[np.ndarray]] = [[] for _ in ENSEMBLE_SEEDS]
    models = []
    for item, seed in zip(manifest["members"], ENSEMBLE_SEEDS):
        if int(item["seed"]) != seed:
            raise RuntimeError("observer member seed/order mismatch")
        path = model_dir / str(item["file"])
        model = MechanicsObserverNet()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        models.append(model)
    for start in range(0, len(normalized), 8192):
        x = torch.as_tensor(normalized[start:start + 8192], dtype=torch.float32)
        with torch.no_grad():
            for index, model in enumerate(models):
                probability, conditional, axiality = model(x)
                batches[index].append(
                    torch.stack((probability * conditional, probability, axiality), dim=1)
                    .cpu()
                    .numpy()
                )
    member = [np.concatenate(parts, axis=0) for parts in batches]
    ensemble = np.mean(np.stack(member, axis=0), axis=0)
    observable = _observable_loaded(data["features"])
    if apply_observable_zero:
        for prediction in member:
            prediction[~observable, 0] = 0.0
        ensemble[~observable, 0] = 0.0
    return member, ensemble, observable

def _episode_integration_metrics(
    data: dict[str, np.ndarray], prediction: np.ndarray, conservative: np.ndarray
) -> dict[str, float]:
    true_force = data["load_force_N"].astype(np.float64)
    true_axiality = data["axiality"].astype(np.float64)
    predicted_axiality = prediction[:, 2].astype(np.float64)
    point_errors = []
    conservative_errors = []
    for episode in np.unique(data["episode_id"]):
        index = np.flatnonzero(data["episode_id"] == episode)
        truth = float(integrate_irreversible(true_force[index], true_axiality[index], DT_S)[-1])
        point = float(integrate_irreversible(prediction[index, 0], predicted_axiality[index], DT_S)[-1])
        upper = float(integrate_irreversible(conservative[index], predicted_axiality[index], DT_S)[-1])
        point_errors.append(point - truth)
        conservative_errors.append(upper - truth)
    point = np.asarray(point_errors)
    upper = np.asarray(conservative_errors)
    return {
        "episodes": int(point.size),
        "point_final_irr_mae_mm": float(np.mean(np.abs(point))),
        "point_final_irr_abs95_mm": float(np.quantile(np.abs(point), 0.95)),
        "conservative_episode_coverage": float(np.mean(upper >= 0.0)),
        "conservative_low_underprediction_rate": float(np.mean(upper < -0.002)),
        "conservative_median_overprediction_mm": float(np.median(upper)),
    }
