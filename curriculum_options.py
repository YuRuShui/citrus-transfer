import numpy as np

DOMAIN_CODES = {
    "friction": 11,
    "transfer_amplitude": 23,
    "transfer_frequency": 29,
    "pose_translation": 31,
    "pose_angle": 37,
    "pose_axis": 41,
}

PROTECTED_OPTIONS_KEYS = (
    "friction_scale_override",
    "transfer_disturbance",
    "pose_offset_m",
    "pose_offset_quat_wxyz",
    "sample_id",
    "split",
)

def _rng(seed: int, stage_index: int, episode_index: int, domain_code: int) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence([seed, stage_index, episode_index, domain_code])
    )

def _uniform_single(rng: np.random.Generator, low: float, high: float) -> float:
    return float(rng.uniform(low, high))

def _random_rotation_quat(rng: np.random.Generator, angle_deg_range: tuple[float, float]) -> tuple[float, float, float, float]:
    angle_deg = float(rng.uniform(angle_deg_range[0], angle_deg_range[1]))
    angle_rad = np.radians(angle_deg)
    axis = rng.uniform(-1.0, 1.0, 3)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-10:
        axis = np.array([1.0, 0.0, 0.0])
        axis_norm = 1.0
    axis = axis / axis_norm
    half = angle_rad / 2.0
    sin_half = np.sin(half)
    return (
        float(np.cos(half)),
        float(axis[0] * sin_half),
        float(axis[1] * sin_half),
        float(axis[2] * sin_half),
    )
