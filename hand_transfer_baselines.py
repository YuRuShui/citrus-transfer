from __future__ import annotations

import argparse

import gymnasium as gym

import numpy as np

import citrus_hand_transfer_env

def normalized_speed(speed: float) -> float:
    return float(np.clip((2.0 * speed - 1050.0) / 950.0, -1.0, 1.0))

def baseline_action(
    observation: dict[str, np.ndarray], step: int, mode: str
) -> np.ndarray:
    raw = np.ones(6, dtype=np.float32)
    if mode == "sequential_close":
        raw.fill(0.0)
        count = min(6, 1 + step // 10)
        raw[:count] = 1.0
    elif mode == "FFC":
        contact = observation["hand_contact_observed"] > 0.5
        raw[contact] = 0.0
    elif mode != "fixed_close":
        raise ValueError(f"unknown baseline mode: {mode}")
    speed = np.full(6, normalized_speed(350.0), dtype=np.float32)
    return np.concatenate((raw, speed)).astype(np.float32)
