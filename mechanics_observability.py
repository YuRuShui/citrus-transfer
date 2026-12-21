from __future__ import annotations

from typing import Mapping

import numpy as np

from fruit_virtual_mechanics import PAPER_AXIAL_BURGERS, PAPER_RADIAL_BURGERS
from rh56_force_sensing import N_TO_GF

_OBS_ARRAYS: tuple[tuple[str, int], ...] = (
    ("hand_force_gf", 6),
    ("hand_force_delta_gf", 6),
    ("hand_actangle_raw", 6),
    ("hand_target_raw", 6),
    ("hand_tracking_error_raw", 6),
    ("hand_speed_command", 6),
    ("hand_contact_observed", 6),
    ("fruit_relative_position_m", 3),
    ("fruit_relative_rotation_6d", 6),
    ("fruit_size_estimate_m", 2),
    ("fruit_relative_linear_velocity_estimate_m_s", 3),
    ("fruit_relative_angular_velocity_estimate_rad_s", 3),
    ("palm_twist_world", 6),
    ("previous_action", 12),
    ("supervisor_phase", 11),
    ("supervisor_phase_progress", 1),
)

OBSERVATION_FEATURE_NAMES = tuple(
    f"{name}_{index}" for name, size in _OBS_ARRAYS for index in range(size)
)

def _finite_array(value: object, size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size != size or not np.all(np.isfinite(array)):
        raise ValueError(f"observation field {name!r} must be finite with size {size}")
    return array

def observation_features(observation: Mapping[str, object]) -> np.ndarray:
    """Return only policy-visible observation features in a fixed order."""

    values: list[float] = []
    for name, size in _OBS_ARRAYS:
        values.extend(_finite_array(observation[name], size, name))
    return np.asarray(values, dtype=np.float64)

def observation_feature_dict(observation: Mapping[str, object]) -> dict[str, float]:
    values = observation_features(observation)
    return dict(zip(OBSERVATION_FEATURE_NAMES, map(float, values)))

def derived_sensor_features(observation: Mapping[str, object]) -> dict[str, float]:
    force_N = np.abs(_finite_array(observation["hand_force_gf"], 6, "hand_force_gf")) / N_TO_GF
    four = float(np.sum(force_N[:4]))
    thumb = float(np.sum(force_N[4:]))
    return {
        "sensor_sum_N": float(np.sum(force_N)),
        "sensor_half_sum_N": float(0.5 * np.sum(force_N)),
        "four_finger_sum_N": four,
        "thumb_sum_N": thumb,
        "opposed_min_N": min(four, thumb),
        "opposed_max_N": max(four, thumb),
    }

def burgers_eta0(force_N: np.ndarray | float, axiality: np.ndarray | float) -> np.ndarray:
    force = np.clip(np.asarray(force_N, dtype=np.float64), 0.0, 45.0)
    weight = np.clip(np.asarray(axiality, dtype=np.float64), 0.0, 1.0)
    radial = (PAPER_RADIAL_BURGERS.eta0_intercept_N_s_per_mm
              + PAPER_RADIAL_BURGERS.eta0_slope_s_per_mm * force)
    axial = (PAPER_AXIAL_BURGERS.eta0_intercept_N_s_per_mm
             + PAPER_AXIAL_BURGERS.eta0_slope_s_per_mm * force)
    return radial + weight * (axial - radial)

def integrate_irreversible(force: np.ndarray, axiality: np.ndarray, dt_s: float) -> np.ndarray:
    """Integrate a thresholded diagnostic. Observer calibration uses observer_targets."""
    model_force = np.where(force >= 5.0, np.clip(force, 0.0, 45.0), 0.0)
    return np.cumsum(model_force / burgers_eta0(model_force, axiality) * float(dt_s))
