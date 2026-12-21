"""Transfer environment with joint fruit sampling."""

from __future__ import annotations

import threading
from typing import Any

import gymnasium as gym

import citrus_hand_transfer_env as base_env
from joint_fruit_sampler import HybridDomainRandomizer


ENV_ID = "CitrusTransferFruitSampling"
_INIT_LOCK = threading.RLock()


class FruitSamplingEnv(base_env.CitrusHandTransferEnv):
    def __init__(self, *, allow_test_split: bool = False, **kwargs: Any) -> None:
        self._allow_test_split = bool(allow_test_split)
        with _INIT_LOCK:
            original = base_env.HandTransferDomainRandomizer
            base_env.HandTransferDomainRandomizer = HybridDomainRandomizer
            try:
                super().__init__(**kwargs)
            finally:
                base_env.HandTransferDomainRandomizer = original
        self.randomizer.configure_runtime_split(self._dataset_split, self._allow_test_split)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        options = dict(options or {})
        split = options.get("split", self._dataset_split or "")
        if split == "test" and not self._allow_test_split:
            raise PermissionError("This environment does not allow test samples")
        if split == "train" and "sample_id" in options:
            raise ValueError("synthetic train split does not accept sample_id")
        if seed is not None and split == "train":
            self.randomizer.restart_sequence()
        return super().reset(seed=seed, options=options)

    def _info(self) -> dict[str, Any]:
        info = super()._info()
        info["gym_id"] = ENV_ID
        info["environment_version"] = "joint_fruit_sampling"
        info["test_split_requested"] = self._allow_test_split
        info["test_split_allowed"] = self._allow_test_split
        return info


