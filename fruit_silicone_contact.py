"""Named orange-to-RH56 silicone contact-pair helpers."""

from __future__ import annotations

import mujoco
import numpy as np


SILICONE_PAIR_PREFIX = "orange_silicone_"
NOMINAL_SILICONE_SLIDING_FRICTION = 1.275
PAPER_SILICONE_SLIDING_FRICTION_RANGE = (1.273, 1.324)


def silicone_pair_ids(model: mujoco.MjModel) -> np.ndarray:
    """Return all explicitly named orange/silicone pair ids."""

    pair_ids = [
        pair_id
        for pair_id in range(model.npair)
        if (
            name := mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_PAIR, pair_id
            )
        )
        is not None
        and name.startswith(SILICONE_PAIR_PREFIX)
    ]
    if not pair_ids:
        raise ValueError("scene has no named orange/silicone contact pairs")
    return np.asarray(pair_ids, dtype=np.int32)


def set_silicone_sliding_friction(
    model: mujoco.MjModel, coefficient: float
) -> None:
    """Override only the two tangential coefficients of the named pairs."""

    value = float(coefficient)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("silicone sliding friction must be positive and finite")
    pair_ids = silicone_pair_ids(model)
    model.pair_friction[pair_ids, 0] = value
    model.pair_friction[pair_ids, 1] = value
