"""Sample training fruit jointly and use supplied measurements for evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from value_records import immutable_record
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

import hand_transfer_randomization as sampling


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "docs" / "fruit_sampler_config.json"


def _sample_from_row(row: dict[str, Any]) -> sampling.CitrusPhysicalSample:
    return sampling.CitrusPhysicalSample(
        sample_id=int(row["sample_id"]),
        mass_kg=float(row["mass_g"]) / 1000.0,
        axial_diameter_m=float(row["axial_diameter_mm"]) / 1000.0,
        radial_diameter_m=float(row["radial_diameter_mm"]) / 1000.0,
    )


@dataclass
class HybridFruitDataset:
    config: dict[str, Any]
    validation_rows: list[dict[str, Any]] | None = None
    test_rows: list[dict[str, Any]] | None = None
    sequence_index: int = 0
    last_sequence_index: int | None = None

    @classmethod
    def create(cls) -> "HybridFruitDataset":
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if config["version"] != "fruit_sampler_config":
            raise ValueError("Expected the joint fruit sampler configuration")
        return cls(config)

    @property
    def path(self) -> Path:
        return CONFIG_PATH

    @property
    def samples(self) -> list[sampling.CitrusPhysicalSample]:
        rows = self.validation_rows or []
        if self.test_rows:
            rows = rows + self.test_rows
        return [_sample_from_row(row) for row in rows]

    def restart_sequence(self) -> None:
        self.sequence_index = 0
        self.last_sequence_index = None

    def begin_episode(self) -> None:
        self.last_sequence_index = None

    def _generate(self, rng: np.random.Generator) -> sampling.CitrusPhysicalSample:
        parameters = self.config["sampling"]
        mean = np.asarray(parameters["latent_mean"], dtype=np.float64)
        sd = np.asarray(parameters["latent_sd"], dtype=np.float64)
        corr = np.asarray(parameters["latent_correlation"], dtype=np.float64)
        chol = np.linalg.cholesky(corr)
        constraints = self.config["physical_constraints"]
        bounds = np.asarray(constraints["parameter_bounds"], dtype=np.float64)
        density_min, density_max = constraints["density_kg_m3"]
        ratio_min, ratio_max = constraints["axial_to_radial_ratio"]
        beta = np.asarray(constraints["mass_volume_regression_g_per_cm3"], dtype=np.float64)
        residual_min, residual_max = constraints["mass_volume_residual_g"]
        for _ in range(100000):
            value = mean + chol @ rng.standard_normal(size=3) * sd
            volume_cm3 = np.pi / 6.0 * value[2] ** 2 * value[1] / 1000.0
            density = (value[0] / 1000.0) / (volume_cm3 * 1e-6)
            ratio = value[1] / value[2]
            residual = value[0] - (beta[0] + beta[1] * volume_cm3)
            if (
                np.all(value >= bounds[:, 0])
                and np.all(value <= bounds[:, 1])
                and density_min <= density <= density_max
                and ratio_min <= ratio <= ratio_max
                and residual_min <= residual <= residual_max
                and value[1] <= value[2]
            ):
                sequence_index = self.sequence_index
                self.sequence_index += 1
                self.last_sequence_index = sequence_index
                synthetic_id = 1_000_000 + sequence_index
                return sampling.CitrusPhysicalSample(
                    sample_id=synthetic_id,
                    mass_kg=float(value[0]) / 1000.0,
                    axial_diameter_m=float(value[1]) / 1000.0,
                    radial_diameter_m=float(value[2]) / 1000.0,
                )
        raise RuntimeError("continuous synthetic sampler exceeded rejection limit")

    def sample(self, rng: np.random.Generator) -> sampling.CitrusPhysicalSample:
        return self._generate(rng)

    def load_validation(self) -> None:
        if self.validation_rows is None:
            raise ValueError("Supply fruit parameters before calling evaluation reset")

    def load_test(self) -> None:
        if self.test_rows is None:
            raise ValueError("Supply fruit parameters before calling evaluation reset")

    def assert_test_authorized(self) -> None:
        self.load_test()

    def split_ids(self, *, seed: int = 20260724) -> dict[str, tuple[int, ...]]:
        return {
            "train": (),
            "validation": tuple(int(row["sample_id"]) for row in self.validation_rows or ()),
            "test": tuple(int(row["sample_id"]) for row in self.test_rows or ()),
        }

    def get(self, sample_id: int) -> sampling.CitrusPhysicalSample:
        for row in self.validation_rows or []:
            if int(row["sample_id"]) == int(sample_id):
                return _sample_from_row(row)
        for row in self.test_rows or []:
            if int(row["sample_id"]) == int(sample_id):
                return _sample_from_row(row)
        raise ValueError(f"real sample_id {sample_id} is not loaded in this environment")


@immutable_record
class HybridRandomizationSample(sampling.HandTransferRandomizationSample):
    source_type: str = "synthetic"
    sampling_algorithm_revision: str = ""
    synthetic_sequence_index: int | None = None

    def as_info(self) -> dict[str, object]:
        info = dict(super().as_info())
        info.update({
            "sampling": "continuous_synthetic" if self.source_type == "synthetic" else "real_complete_triplet",
            "source_type": self.source_type,
            "sampling_algorithm_revision": self.sampling_algorithm_revision,
            "synthetic_sequence_index": self.synthetic_sequence_index,
            "runtime_csv_dependency": False,
            "individual_mechanics_binding": False,
            "marginal_source": "published_table2_mean_sd",
            "dependence_source": "sampler_calibration_only",
            "mechanics_parameter_source": "published_table5_group_mean",
            "privileged_state": True,
        })
        return info


class HybridDomainRandomizer(sampling.HandTransferDomainRandomizer):
    """Apply fruit geometry for the selected data split."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        config: sampling.HandTransferRandomizationConfig | None = None,
    ) -> None:
        self.hybrid_dataset = HybridFruitDataset.create()
        self.runtime_split = ""
        self.allow_test_split = False
        super().__init__(model, dataset=self.hybrid_dataset, config=config)

    def configure_runtime_split(self, split: str | None, allow_test_split: bool) -> None:
        self.runtime_split = split or ""
        self.allow_test_split = bool(allow_test_split)
        if self.runtime_split == "test" and not self.allow_test_split:
            raise ValueError("test split requires allow_test_split=True")

    def reset(self, *args: Any, **kwargs: Any) -> HybridRandomizationSample:
        split = kwargs.get("split", "")
        sample_id = kwargs.get("sample_id")
        if split == "train":
            if sample_id is not None:
                raise ValueError("synthetic train split does not accept real sample_id")
            self.hybrid_dataset.begin_episode()
            kwargs["split"] = ""
        elif split == "validation":
            self.hybrid_dataset.load_validation()
        elif split == "test":
            if not self.allow_test_split:
                raise PermissionError("Enable the test split before requesting test samples")
            self.hybrid_dataset.assert_test_authorized()
            self.hybrid_dataset.load_test()
        result = super().reset(*args, **kwargs)
        source_type = "synthetic" if result.fruit.sample_id >= 1_000_000 else "real"
        self.sample = HybridRandomizationSample(
            enabled=result.enabled,
            fruit=result.fruit,
            fruit_quaternion_wxyz=result.fruit_quaternion_wxyz,
            friction_scale=result.friction_scale,
            pose_offset_m=result.pose_offset_m,
            pose_offset_quat_wxyz=result.pose_offset_quat_wxyz,
            split="train" if split == "train" else result.split,
            rng_scheme=result.rng_scheme,
            source_type=source_type,
            sampling_algorithm_revision=self.hybrid_dataset.config["sampling_algorithm_revision"],
            synthetic_sequence_index=self.hybrid_dataset.last_sequence_index if source_type == "synthetic" else None,
        )
        return self.sample

    def restart_sequence(self) -> None:
        self.hybrid_dataset.restart_sequence()
