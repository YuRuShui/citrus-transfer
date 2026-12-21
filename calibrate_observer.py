"""Select the loaded-probability threshold and conservative load allowance using calibration episodes. Export the five fitted observer members with their calibration."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from observer_predictions import (
    DT_S,
    _episode_integration_metrics,
    _member_predictions,
    _read_dataset,
)
from observer_targets import irreversible_increment_mm
from online_mechanics_observer import MODEL_VERSION, RUNTIME_VERSION
from paper_paths import OBSERVER_WORKDIR
from train_observer import OUTPUT_ROOT as SOURCE_ROOT


ROOT = Path(__file__).resolve().parent
SOURCE_MODEL_DIR = SOURCE_ROOT / "models"
OUTPUT_ROOT = OBSERVER_WORKDIR / "calibrated"
OUTPUT_MODEL_DIR = OUTPUT_ROOT / "models"
CALIBRATION_VERSION = "mechanics_observer_calibration"


def _atomic_new_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise RuntimeError(f"Existing calibration file has different contents: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(encoded, encoding="utf-8")
    os.replace(temporary, path)


def _copy_member(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if source.read_bytes() != target.read_bytes():
            raise FileExistsError(f"An observer with different weights already exists at {target}")
        return
    temporary = target.with_suffix(target.suffix + ".partial")
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)


def _select_threshold(
    calibration: dict[str, np.ndarray], probability: np.ndarray
) -> tuple[float, dict[str, Any]]:
    truth = calibration["load_force_N"].astype(np.float64)
    contact_detected = np.any(np.abs(calibration["features"][:, :6]) > 0.0, axis=1)
    low = (truth > 0.0) & (truth < 5.0)
    mid_high = truth >= 5.0
    reference_low_false_negatives = int(np.sum(~contact_detected[low]))
    candidates = np.unique(np.r_[0.0, probability[low], probability[mid_high]])
    feasible: list[float] = []
    for candidate in candidates:
        predicted = probability >= candidate
        if (
            int(np.sum(~predicted[low])) <= reference_low_false_negatives
            and int(np.sum(~predicted[mid_high])) == 0
        ):
            feasible.append(float(candidate))
    if not feasible:
        raise RuntimeError("No loaded-state threshold meets the calibration criteria")
    threshold = max(feasible)
    predicted = probability >= threshold
    return threshold, {
        "selection_population": "independent_observer_calibration_only",
        "selection_rule": (
            "maximum ensemble mean loaded probability threshold with 0 false "
            "negatives at F_load>=5 N and no more 0-5 N false negatives than "
            "the reference rule based on nonzero hand force"
        ),
        "reference_low_load_false_negative_budget": reference_low_false_negatives,
        "selected_low_load_false_negatives": int(np.sum(~predicted[low])),
        "selected_mid_high_false_negatives": int(np.sum(~predicted[mid_high])),
        "drl_performance_used": False,
        "validation_or_test_used": False,
    }


def _confusion(
    truth_force: np.ndarray, predicted_loaded: np.ndarray
) -> dict[str, dict[str, float | int]]:
    loaded = truth_force > 0.0
    regimes = {
        "zero": truth_force == 0.0,
        "positive_0_to_5_N": (truth_force > 0.0) & (truth_force < 5.0),
        "within_5_to_45_N": (truth_force >= 5.0) & (truth_force <= 45.0),
        "above_45_N": truth_force > 45.0,
    }
    result: dict[str, dict[str, float | int]] = {}
    for name, mask in regimes.items():
        tp = int(np.sum(predicted_loaded[mask] & loaded[mask]))
        fp = int(np.sum(predicted_loaded[mask] & ~loaded[mask]))
        fn = int(np.sum(~predicted_loaded[mask] & loaded[mask]))
        tn = int(np.sum(~predicted_loaded[mask] & ~loaded[mask]))
        result[name] = {
            "n": int(mask.sum()),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
            "false_negative_rate": float(fn / (tp + fn)) if tp + fn else 0.0,
        }
    return result


def _zero_creep(
    data: dict[str, np.ndarray], prediction: np.ndarray, conservative: np.ndarray
) -> dict[str, dict[str, float]]:
    truth = data["load_force_N"].astype(np.float64)
    episode_ids = data["episode_id"]
    point_values: list[float] = []
    conservative_values: list[float] = []
    for episode_id in np.unique(episode_ids):
        zero = (episode_ids == episode_id) & (truth == 0.0)
        point_values.append(
            float(np.sum(irreversible_increment_mm(
                prediction[zero, 0], prediction[zero, 2], DT_S
            )))
        )
        conservative_values.append(
            float(np.sum(irreversible_increment_mm(
                conservative[zero], prediction[zero, 2], DT_S
            )))
        )
    result: dict[str, dict[str, float]] = {}
    for name, values in (
        ("point_x_irr_mm", point_values),
        ("conservative_x_irr_mm", conservative_values),
    ):
        array = np.asarray(values, dtype=np.float64)
        result[name] = {
            "mean": float(np.mean(array)),
            "median": float(np.median(array)),
            "p95": float(np.quantile(array, 0.95)),
            "p99": float(np.quantile(array, 0.99)),
            "max": float(np.max(array)),
            "exact_zero_episode_fraction": float(np.mean(array == 0.0)),
        }
    return result


def _role_audit(
    role: str,
    source_manifest: dict[str, Any],
    threshold: float,
    q99: float,
) -> dict[str, Any]:
    data = _read_dataset(role)
    members, ensemble, _ = _member_predictions(
        data,
        source_manifest,
        model_dir=SOURCE_MODEL_DIR,
        apply_observable_zero=False,
    )
    truth = data["load_force_N"].astype(np.float64)
    probability = ensemble[:, 1].astype(np.float64)
    loaded_gate = probability >= threshold
    # _member_predictions stores each member's p_i*F_i in column zero.
    point = np.mean(np.stack([item[:, 0] for item in members], axis=0), axis=0)
    point = np.where(loaded_gate, point, 0.0)
    conservative = np.where(loaded_gate, point + q99, 0.0)
    runtime_prediction = ensemble.copy()
    runtime_prediction[:, 0] = point
    loaded = truth > 0.0
    return {
        "steps": int(len(truth)),
        "episodes": int(len(np.unique(data["episode_id"]))),
        "confusion": _confusion(truth, loaded_gate),
        "loaded_step_conservative_coverage": float(
            np.mean(conservative[loaded] >= truth[loaded])
        ),
        "episode_metrics": _episode_integration_metrics(
            data, runtime_prediction, conservative
        ),
        "zero_load_false_creep": _zero_creep(
            data, runtime_prediction, conservative
        ),
        "point_force_formula": "mean_member_p_times_conditional_force",
    }


def _uncalibrated_role_metrics(
    role: str, source_manifest: dict[str, Any]
) -> dict[str, Any]:
    data = _read_dataset(role)
    members, ensemble, _ = _member_predictions(
        data,
        source_manifest,
        model_dir=SOURCE_MODEL_DIR,
        apply_observable_zero=False,
    )
    truth = data["load_force_N"].astype(np.float64)
    observable = np.any(np.abs(data["features"][:, :6]) > 0.0, axis=1)
    member_stack = np.stack(members, axis=0).astype(np.float64)
    member_probability = member_stack[:, :, 1]
    member_conditional = np.divide(
        member_stack[:, :, 0],
        member_probability,
        out=np.zeros_like(member_probability),
        where=member_probability > 0.0,
    )
    point = np.where(
        observable,
        np.mean(member_probability, axis=0)
        * np.mean(member_conditional, axis=0),
        0.0,
    )
    conservative = np.where(
        observable,
        point + float(source_manifest["calibration_force_residual_q99_N"]),
        0.0,
    )
    prediction = ensemble.copy()
    prediction[:, 0] = point
    loaded = truth > 0.0
    return {
        "confusion": _confusion(truth, observable),
        "loaded_step_conservative_coverage": float(
            np.mean(conservative[loaded] >= truth[loaded])
        ),
        "episode_metrics": _episode_integration_metrics(
            data, prediction, conservative
        ),
        "zero_load_false_creep": _zero_creep(data, prediction, conservative),
        "point_force_formula": "mean_probability_times_mean_conditional_force",
    }


def calibrate() -> dict[str, Any]:
    source_manifest_path = SOURCE_MODEL_DIR / "ensemble_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    calibration = _read_dataset("calibration")
    _, calibration_prediction, _ = _member_predictions(
        calibration,
        source_manifest,
        model_dir=SOURCE_MODEL_DIR,
        apply_observable_zero=False,
    )
    threshold, selection = _select_threshold(
        calibration, calibration_prediction[:, 1].astype(np.float64)
    )
    truth = calibration["load_force_N"].astype(np.float64)
    loaded = truth > 0.0
    if not loaded.any() or not 0 < threshold < 1:
        raise ValueError("Calibration requires loaded examples and a threshold strictly between 0 and 1")
    calibration_gate = calibration_prediction[:, 1] >= threshold
    point = np.where(
        calibration_gate,
        calibration_prediction[:, 0].astype(np.float64),
        0.0,
    )
    q99 = float(max(0.0, np.quantile(truth[loaded] - point[loaded], 0.99)))
    report = {
        "calibration_version": CALIBRATION_VERSION,
        "runtime_version": RUNTIME_VERSION,
        "source_model_version": MODEL_VERSION,
        "loaded_probability_threshold": threshold,
        "threshold_selection": selection,
        "calibration_force_residual_q99_N": q99,
        "source_fit_q99_N": float(
            source_manifest["calibration_force_residual_q99_N"]
        ),
        "q99_difference_N": q99
        - float(source_manifest["calibration_force_residual_q99_N"]),
        "fit": _role_audit("fit", source_manifest, threshold, q99),
        "calibration": _role_audit(
            "calibration", source_manifest, threshold, q99
        ),
        "reference_predictions": {
            "fit": _uncalibrated_role_metrics("fit", source_manifest),
            "calibration": _uncalibrated_role_metrics("calibration", source_manifest),
        },
        "data_boundary": {
            "fit_and_calibration_independent": True,
            "calibration_only_gate_selection": True,
            "drl_run_read": False,
            "validation_read": False,
            "test_read": False,
        },
    }
    calibration_path = OUTPUT_MODEL_DIR / "runtime_calibration.json"
    _atomic_new_json(calibration_path, report)

    members = source_manifest["members"]
    for member in members:
        _copy_member(
            SOURCE_MODEL_DIR / str(member["file"]),
            OUTPUT_MODEL_DIR / str(member["file"]),
        )
    manifest = dict(source_manifest)
    manifest["data"] = {
        role: {**entry, "path": f"../../fit/data/{role}.npz"}
        for role, entry in source_manifest["data"].items()
    }
    manifest["runtime_version"] = RUNTIME_VERSION
    manifest["observer_asset_version"] = "calibrated_mechanics_observer"
    manifest["calibration_loaded_probability_threshold"] = threshold
    manifest["calibration_force_residual_q99_N"] = q99
    manifest["runtime_calibration_file"] = calibration_path.name
    manifest["source_observer_manifest"] = "../../fit/models/ensemble_manifest.json"
    manifest["force_semantics"] = {
        **dict(source_manifest["force_semantics"]),
        "exact_zero_source": "canonical_policy_visible_all_zero_observation",
        "point_force_formula": "mean_member_p_times_conditional_force",
        "loaded_gate_source": "ensemble_mean_loaded_probability",
        "loaded_gate_role": "point_and_conservative_activation",
        "lower_dead_zone": False,
        "upper_force_cap_N": None,
    }
    manifest_path = OUTPUT_MODEL_DIR / "ensemble_manifest.json"
    _atomic_new_json(manifest_path, manifest)

    provenance = {
        "asset_version": "calibrated_mechanics_observer",
        "runtime_version": RUNTIME_VERSION,
        "five_member_weights_refit": False,
        "member_origin": "byte-identical copies of the independently fitted Burgers models",
        "fit_data": {**source_manifest["data"]["fit"], "path": "../fit/data/fit.npz"},
        "calibration_data": {**source_manifest["data"]["calibration"], "path": "../fit/data/calibration.npz"},
        "selection_data": "observer calibration only",
        "validation_or_test_used": False,
        "drl_performance_used": False,
    }
    provenance_path = OUTPUT_ROOT / "CALIBRATION_PROVENANCE.json"
    _atomic_new_json(provenance_path, provenance)
    status_record = {
        "status": "CALIBRATED_MECHANICS_OBSERVER",
        "model_version": MODEL_VERSION,
        "runtime_version": RUNTIME_VERSION,
        "source_asset_overwritten": False,
    }
    _atomic_new_json(OUTPUT_MODEL_DIR / "observer_status.json", status_record)
    return {
        "status": status_record["status"],
        "model_dir": str(OUTPUT_MODEL_DIR),
        "loaded_probability_threshold": threshold,
        "q99_N": q99,
    }


if __name__ == "__main__":
    argparse.ArgumentParser(description="Calibrate the fitted observer on independent data.").parse_args()
    print(json.dumps(calibrate(), ensure_ascii=False, indent=2))
