"""Targets and Burgers integration for the online mechanics observer."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from fruit_virtual_mechanics import PAPER_AXIAL_BURGERS, PAPER_RADIAL_BURGERS
from mechanics_observability import (
    OBSERVATION_FEATURE_NAMES,
    observation_feature_dict,
    observation_features,
)


TARGET_FORCE = "burgers_load_force_N"
OBSERVER_TARGET_VERSION = "mechanics_observer_targets"


def load_regime(force_N: float) -> str:
    force = max(0.0, float(force_N))
    if force == 0.0:
        return "zero_load"
    if force < 5.0:
        return "positive_below_calibration"
    if force <= 45.0:
        return "within_calibration"
    return "positive_above_calibration"


def burgers_parameter_force(force_N: np.ndarray | float) -> np.ndarray:
    """Return only the material-regression query force in [5, 45] N."""

    load = np.maximum(np.asarray(force_N, dtype=np.float64), 0.0)
    return np.clip(load, 5.0, 45.0)


def burgers_eta0(force_N: np.ndarray | float, axiality: np.ndarray | float) -> np.ndarray:
    parameter_force = burgers_parameter_force(force_N)
    weight = np.clip(np.asarray(axiality, dtype=np.float64), 0.0, 1.0)
    radial = (
        PAPER_RADIAL_BURGERS.eta0_intercept_N_s_per_mm
        + PAPER_RADIAL_BURGERS.eta0_slope_s_per_mm * parameter_force
    )
    axial = (
        PAPER_AXIAL_BURGERS.eta0_intercept_N_s_per_mm
        + PAPER_AXIAL_BURGERS.eta0_slope_s_per_mm * parameter_force
    )
    return radial + weight * (axial - radial)


def irreversible_increment_mm(
    force_N: np.ndarray | float,
    axiality: np.ndarray | float,
    dt_s: float,
) -> np.ndarray:
    load = np.maximum(np.asarray(force_N, dtype=np.float64), 0.0)
    dt = float(dt_s)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt_s must be finite and positive")
    return load / burgers_eta0(load, axiality) * dt


def integrate_irreversible(
    force_N: np.ndarray,
    axiality: np.ndarray,
    dt_s: float,
) -> np.ndarray:
    return np.cumsum(irreversible_increment_mm(force_N, axiality, dt_s))


def privileged_targets(info: Mapping[str, object]) -> dict[str, float]:
    """Extract simulation targets for supervised observer training."""

    mechanics = info.get("fruit_virtual_mechanics")
    if not isinstance(mechanics, Mapping):
        raise ValueError("info lacks fruit_virtual_mechanics")
    input_state = mechanics.get("input")
    creep = mechanics.get("creep")
    if not isinstance(input_state, Mapping) or not isinstance(creep, Mapping):
        raise ValueError("malformed fruit_virtual_mechanics info")
    version = str(creep.get("burgers_semantics_version", ""))
    if version != "burgers_load_parameters":
        raise ValueError("observer targets require Burgers mechanics")
    force = max(0.0, float(creep["load_force_N"]))
    parameter_force = float(creep["parameter_force_N"])
    result = {
        "loaded": float(force > 0.0),
        "burgers_load_force_N": force,
        "burgers_parameter_force_N": parameter_force,
        "force_weighted_axiality": float(input_state["force_weighted_axiality"]),
        "irreversible_displacement_mm": float(creep["irreversible_displacement_mm"]),
    }
    if not np.all(np.isfinite(tuple(result.values()))):
        raise ValueError("Burgers target contains NaN/Inf")
    if not 5.0 <= parameter_force <= 45.0:
        raise ValueError("Burgers parameter-force target is outside [5,45] N")
    return result


__all__ = [
    "OBSERVATION_FEATURE_NAMES",
    "OBSERVER_TARGET_VERSION",
    "TARGET_FORCE",
    "burgers_eta0",
    "burgers_parameter_force",
    "integrate_irreversible",
    "irreversible_increment_mm",
    "load_regime",
    "observation_feature_dict",
    "observation_features",
    "privileged_targets",
]
