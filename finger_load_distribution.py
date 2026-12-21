from __future__ import annotations

from typing import Mapping

import numpy as np


def _contact_force_N(observation: Mapping[str, np.ndarray]) -> np.ndarray:
    force_gf = np.asarray(observation["hand_force_gf"], dtype=np.float64)
    if force_gf.shape != (6,) or not np.all(np.isfinite(force_gf)):
        raise ValueError("hand_force_gf must be a finite six-channel vector")
    return np.abs(force_gf) * 0.00980665

def five_finger_concentration(
    observation: Mapping[str, np.ndarray],
    minimum_loaded_force_N: float = 1.5,
) -> float:
    """Return sensor-channel load concentration in [0, 1]."""

    if not np.isfinite(minimum_loaded_force_N) or minimum_loaded_force_N <= 0.0:
        raise ValueError("minimum_loaded_force_N must be finite and positive")

    channel_force = _contact_force_N(observation)
    grouped = np.asarray(
        [
            channel_force[0],
            channel_force[1],
            channel_force[2],
            channel_force[3],
            channel_force[4] + channel_force[5],
        ],
        dtype=np.float64,
    )
    total = float(grouped.sum())
    if total < float(minimum_loaded_force_N):
        return 0.0
    max_share = float(np.max(grouped) / total)
    return float(np.clip((max_share - 0.2) / 0.8, 0.0, 1.0))


def five_finger_force_shares(observation: Mapping[str, np.ndarray]) -> np.ndarray:
    """Return five grouped force shares for channel-local attenuation."""

    channel_force = _contact_force_N(observation)
    grouped = np.asarray(
        [
            channel_force[0],
            channel_force[1],
            channel_force[2],
            channel_force[3],
            channel_force[4] + channel_force[5],
        ],
        dtype=np.float64,
    )
    total = float(grouped.sum())
    if total <= np.finfo(np.float64).eps:
        return np.zeros(5, dtype=np.float64)
    return grouped / total
