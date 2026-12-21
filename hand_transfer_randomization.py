"""Joint physical randomization for the RH56 hand-transfer task."""

from __future__ import annotations

import csv
from value_records import immutable_record
from pathlib import Path

import mujoco
import numpy as np

from fruit_silicone_contact import silicone_pair_ids


EXPECTED_COLUMNS = [
    "sample_id",
    "mass_g",
    "axial_diameter_mm",
    "radial_diameter_mm",
]
EXPECTED_SAMPLE_COUNT = 162
DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent
    / "docs"
    / "citrus_fruit_measurements.csv"
)


@immutable_record
class CitrusPhysicalSample:
    sample_id: int
    mass_kg: float
    axial_diameter_m: float
    radial_diameter_m: float

    @property
    def radii_m(self) -> tuple[float, float, float]:
        radial = 0.5 * self.radial_diameter_m
        return (radial, radial, 0.5 * self.axial_diameter_m)

    @property
    def volume_m3(self) -> float:
        return float(
            np.pi
            / 6.0
            * self.radial_diameter_m**2
            * self.axial_diameter_m
        )

    @property
    def implicit_density_kg_m3(self) -> float:
        return self.mass_kg / self.volume_m3


@immutable_record
class CitrusMeasurementDataset:
    """Load and validate the citrus fruit measurement dataset."""

    path: Path
    samples: list[CitrusPhysicalSample]

    def __new__(cls, path: Path = DEFAULT_DATASET_PATH) -> 'CitrusMeasurementDataset':
        samples = []

        with open(path) as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != EXPECTED_COLUMNS:
                raise ValueError(
                    f"CSV columns {reader.fieldnames} != expected {EXPECTED_COLUMNS}"
                )

            for i, row in enumerate(reader):
                try:
                    sample = CitrusPhysicalSample(
                        sample_id=int(row["sample_id"]),
                        mass_kg=float(row["mass_g"]) / 1000.0,
                        axial_diameter_m=float(row["axial_diameter_mm"]) / 1000.0,
                        radial_diameter_m=float(row["radial_diameter_mm"]) / 1000.0,
                    )
                    samples.append(sample)
                except ValueError as e:
                    raise ValueError(f"row {i}: {e}") from e

            if len(samples) != EXPECTED_SAMPLE_COUNT:
                raise ValueError(
                    f"Expected {EXPECTED_SAMPLE_COUNT} samples, got {len(samples)}"
                )

        instance = super().__new__(cls)
        object.__setattr__(instance, 'path', path)
        object.__setattr__(instance, 'samples', samples)
        return instance

    def __init__(self, path: Path = DEFAULT_DATASET_PATH) -> None:
        # This method is called after __new__ sets the fields
        pass

    def get(self, sample_id: int) -> CitrusPhysicalSample:
        for sample in self.samples:
            if sample.sample_id == sample_id:
                return sample
        raise ValueError(f"sample_id {sample_id} not found")

    def sample(self, rng: np.random.Generator) -> CitrusPhysicalSample:
        return rng.choice(self.samples)

    def split_ids(
        self, *, seed: int = 20260724
    ) -> dict[str, tuple[int, ...]]:
        indices = np.arange(len(self.samples), dtype=np.int32)
        np.random.default_rng(seed).shuffle(indices)
        ids = tuple(self.samples[int(index)].sample_id for index in indices)
        return {
            "train": ids[:114],
            "validation": ids[114:138],
            "test": ids[138:],
        }


@immutable_record
class HandTransferRandomizationConfig:
    """Configuration for hand-transfer randomization."""

    enabled: bool = True
    friction_scale_range: tuple[float, float] = (0.5, 2.0)
    fruit_quaternion_range: tuple[float, float] = (-0.2, 0.2)
    split_seed: int = 20260724


@immutable_record
class HandTransferRandomizationSample:
    """Randomization state for a single episode."""

    enabled: bool
    fruit: CitrusPhysicalSample
    fruit_quaternion_wxyz: tuple[float, float, float, float]
    friction_scale: float
    pose_offset_m: tuple[float, float, float]
    pose_offset_quat_wxyz: tuple[float, float, float, float]
    split: str = ""
    rng_scheme: str = "named_substreams"

    def as_info(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "sample_id": self.fruit.sample_id,
            "mass_kg": self.fruit.mass_kg,
            "axial_diameter_m": self.fruit.axial_diameter_m,
            "radial_diameter_m": self.fruit.radial_diameter_m,
            "fruit_quaternion_wxyz": self.fruit_quaternion_wxyz,
            "friction_scale": self.friction_scale,
            "pose_offset_m": self.pose_offset_m,
            "pose_offset_quat_wxyz": self.pose_offset_quat_wxyz,
            "split": self.split,
            "rng_scheme": self.rng_scheme,
            "sampling": "paired_row_resampling",
            "privileged_state": True,
        }


class HandTransferDomainRandomizer:
    """Restore XML baselines then apply one paired episode sample."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        dataset: CitrusMeasurementDataset | None = None,
        config: HandTransferRandomizationConfig | None = None,
    ) -> None:
        self.model = model
        self.dataset = dataset or CitrusMeasurementDataset()
        self.config = config or HandTransferRandomizationConfig()
        self._fruit_body_id = self._require(
            mujoco.mjtObj.mjOBJ_BODY, "orange"
        )
        self._outer_geom_id = self._require(
            mujoco.mjtObj.mjOBJ_GEOM, "orange_outer"
        )
        self._inner_geom_id = self._require(
            mujoco.mjtObj.mjOBJ_GEOM, "orange_inner"
        )
        self._navel_geom_id = self._require(
            mujoco.mjtObj.mjOBJ_GEOM, "orange_navel"
        )
        self._center_site_id = self._require(
            mujoco.mjtObj.mjOBJ_SITE, "orange_center"
        )
        self._pair_ids = silicone_pair_ids(model)
        self._baseline_outer_size = model.geom_size[
            self._outer_geom_id
        ].copy()
        self._baseline_inner_size = model.geom_size[
            self._inner_geom_id
        ].copy()
        self._baseline_navel_size = model.geom_size[
            self._navel_geom_id
        ].copy()
        self._baseline_navel_pos = model.geom_pos[
            self._navel_geom_id
        ].copy()
        self._baseline_site_size = model.site_size[
            self._center_site_id
        ].copy()
        self._baseline_mass = float(
            model.body_mass[self._fruit_body_id]
        )
        self._baseline_inertia = model.body_inertia[
            self._fruit_body_id
        ].copy()
        self._baseline_pair_friction = model.pair_friction[
            self._pair_ids
        ].copy()
        self._anchor_body_id = self._require(
            mujoco.mjtObj.mjOBJ_BODY, "fruit_support_anchor"
        )
        self._fruit_joint_id = self._require(
            mujoco.mjtObj.mjOBJ_JOINT, "orange_free"
        )
        self._fruit_qpos_adr = int(model.jnt_qposadr[self._fruit_joint_id])
        self._fruit_dof_adr = int(model.jnt_dofadr[self._fruit_joint_id])

        if self.config.enabled:
            print("Fruit randomization enabled.")
        else:
            print("Randomization disabled - using nominal fruit parameters")

        # Initialize sample attribute
        self.restore_nominal()

    def _uniform_quaternion(self, rng: np.random.Generator) -> np.ndarray:
        """Generate a uniformly distributed random quaternion."""
        angle = rng.uniform(*self.config.fruit_quaternion_range)
        axis = rng.normal(size=3)
        axis = axis / np.linalg.norm(axis)
        cos_a = np.cos(angle / 2)
        sin_a = np.sin(angle / 2)
        return np.array([cos_a, sin_a * axis[0], sin_a * axis[1], sin_a * axis[2]])

    def restore_nominal(self) -> HandTransferRandomizationSample:
        """Restore nominal parameters without randomization."""
        nominal = CitrusPhysicalSample(
            sample_id=0,
            mass_kg=0.25,
            axial_diameter_m=0.08,
            radial_diameter_m=0.06,
        )
        self.sample = HandTransferRandomizationSample(
            enabled=False,
            fruit=nominal,
            fruit_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
            friction_scale=1.0,
            pose_offset_m=(0.0, 0.0, 0.0),
            pose_offset_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            split="",
        )
        return self.sample

    def reset(
        self,
        rng: np.random.Generator,
        data: mujoco.MjData | None = None,
        sample_id: int | None = None,
        friction_scale_override: float | None = None,
        pose_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        pose_offset_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        split: str = "",
        fruit_quaternion_override_wxyz: tuple[float, float, float, float] | None = None,
    ) -> HandTransferRandomizationSample:
        if split not in ("", "train", "validation", "test"):
            raise ValueError(
                f"split must be '', 'train', 'validation', or 'test', "
                f"got {split!r}"
            )
        if len(pose_offset_m) != 3:
            raise ValueError(
                f"pose_offset_m must have length 3, got {len(pose_offset_m)}"
            )
        if len(pose_offset_quat_wxyz) != 4:
            raise ValueError(
                f"pose_offset_quat_wxyz must have length 4, "
                f"got {len(pose_offset_quat_wxyz)}"
            )
        pos_arr = np.asarray(pose_offset_m)
        if not np.all(np.isfinite(pos_arr)):
            raise ValueError(
                f"pose_offset_m contains NaN or Inf: {pose_offset_m}"
            )
        quat_arr = np.asarray(pose_offset_quat_wxyz)
        if not np.all(np.isfinite(quat_arr)):
            raise ValueError(
                f"pose_offset_quat_wxyz contains NaN or Inf: "
                f"{pose_offset_quat_wxyz}"
            )
        if np.all(quat_arr == 0.0):
            raise ValueError(
                f"pose_offset_quat_wxyz must not be all zeros"
            )
        if fruit_quaternion_override_wxyz is not None:
            if len(fruit_quaternion_override_wxyz) != 4:
                raise ValueError(
                    f"fruit_quaternion_override_wxyz must have length 4, "
                    f"got {len(fruit_quaternion_override_wxyz)}"
                )
            qo_arr = np.asarray(fruit_quaternion_override_wxyz)
            if not np.all(np.isfinite(qo_arr)):
                raise ValueError(
                    f"fruit_quaternion_override_wxyz contains NaN or Inf: "
                    f"{fruit_quaternion_override_wxyz}"
                )
            if np.all(qo_arr == 0.0):
                raise ValueError(
                    f"fruit_quaternion_override_wxyz must not be all zeros"
                )

        self.restore_baseline(data)

        # Derive three independent sub-RNGs from the parent RNG
        sub_seeds = rng.integers(0, 2**31, size=3, dtype=np.int64)
        fruit_rng = np.random.default_rng(int(sub_seeds[0]))
        orientation_rng = np.random.default_rng(int(sub_seeds[1]))
        friction_rng = np.random.default_rng(int(sub_seeds[2]))

        effective_split = split
        if sample_id is not None:
            fruit = self.dataset.get(sample_id)
            split_ids = self.dataset.split_ids(seed=self.config.split_seed)
            found = False
            for s, ids in split_ids.items():
                if sample_id in ids:
                    effective_split = s
                    found = True
                    break
            if not found:
                raise ValueError(
                    f"sample_id {sample_id} not found in any split"
                )
            if split and effective_split != split:
                raise ValueError(
                    f"sample_id {sample_id} belongs to split "
                    f"{effective_split!r}, but split={split!r} was requested"
                )
        elif split:
            split_ids = self.dataset.split_ids(seed=self.config.split_seed)
            valid = [s for s in self.dataset.samples
                     if s.sample_id in split_ids[split]]
            if not valid:
                raise ValueError(
                    f"Split {split!r} has no valid samples"
                )
            fruit = fruit_rng.choice(valid)
        else:
            fruit = (
                self.dataset.sample(fruit_rng)
                if self.config.enabled
                else self.sample.fruit
            )

        if fruit_quaternion_override_wxyz is not None:
            qo_arr = np.asarray(fruit_quaternion_override_wxyz)
            qo_arr = qo_arr / np.linalg.norm(qo_arr)
            quaternion = tuple(float(x) for x in qo_arr)
        else:
            quaternion = (
                tuple(float(x) for x in self._uniform_quaternion(orientation_rng))
                if self.config.enabled
                else (1.0, 0.0, 0.0, 0.0)
            )
        friction_scale = (
            friction_scale_override if friction_scale_override is not None
            else float(friction_rng.uniform(*self.config.friction_scale_range))
            if self.config.enabled
            else 1.0
        )
        self.sample = HandTransferRandomizationSample(
            enabled=self.config.enabled,
            fruit=fruit,
            fruit_quaternion_wxyz=quaternion,
            friction_scale=friction_scale,
            pose_offset_m=pose_offset_m,
            pose_offset_quat_wxyz=pose_offset_quat_wxyz,
            split=effective_split,
        )
        self._apply(self.sample, data)
        return self.sample

    def restore_baseline(
        self, data: mujoco.MjData | None = None
    ) -> None:
        model = self.model
        model.geom_size[self._outer_geom_id] = self._baseline_outer_size
        model.geom_size[self._inner_geom_id] = self._baseline_inner_size
        model.geom_size[self._navel_geom_id] = self._baseline_navel_size
        model.geom_pos[self._navel_geom_id] = self._baseline_navel_pos
        model.site_size[self._center_site_id] = self._baseline_site_size
        model.body_mass[self._fruit_body_id] = self._baseline_mass
        model.body_inertia[self._fruit_body_id] = self._baseline_inertia
        model.pair_friction[self._pair_ids] = self._baseline_pair_friction
        self._refresh(data)

    def _apply(
        self,
        sample: HandTransferRandomizationSample,
        data: mujoco.MjData | None,
    ) -> None:
        model = self.model
        radii = np.asarray(sample.fruit.radii_m, dtype=np.float64)
        scale = radii / self._baseline_outer_size
        model.geom_size[self._outer_geom_id] = radii
        model.geom_size[self._inner_geom_id] = (
            self._baseline_inner_size * scale
        )
        navel_scale = float(min(scale[0], scale[2]))
        model.geom_size[self._navel_geom_id] = (
            self._baseline_navel_size * navel_scale
        )
        model.geom_pos[self._navel_geom_id] = (
            self._baseline_navel_pos * scale
        )
        model.site_size[self._center_site_id] = (
            self._baseline_site_size * scale
        )
        mass = sample.fruit.mass_kg
        x_radius, y_radius, z_radius = radii
        model.body_mass[self._fruit_body_id] = mass
        model.body_inertia[self._fruit_body_id] = (
            0.2 * mass * (y_radius**2 + z_radius**2),
            0.2 * mass * (x_radius**2 + z_radius**2),
            0.2 * mass * (x_radius**2 + y_radius**2),
        )
        model.pair_friction[self._pair_ids, 0] = (
            self._baseline_pair_friction[:, 0]
            * sample.friction_scale
        )
        model.pair_friction[self._pair_ids, 1] = (
            self._baseline_pair_friction[:, 1]
            * sample.friction_scale
        )
        self._refresh(data)

    def _quat_to_rotmat(self, q: np.ndarray) -> np.ndarray:
        """Convert (w, x, y, z) quaternion to 3x3 rotation matrix."""
        w, x, y, z = q
        return np.array([
            [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
            [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
            [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y],
        ])

    def _rotmat_to_quat(self, R: np.ndarray) -> np.ndarray:
        """Convert 3x3 rotation matrix to (w, x, y, z) quaternion."""
        trace = R[0, 0] + R[1, 1] + R[2, 2]
        if trace > 0.0:
            s = 0.5 / np.sqrt(trace + 1.0)
            return np.array([
                0.25 / s,
                (R[2, 1] - R[1, 2]) * s,
                (R[0, 2] - R[2, 0]) * s,
                (R[1, 0] - R[0, 1]) * s,
            ])
        if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            return np.array([
                (R[2, 1] - R[1, 2]) / s,
                0.25 * s,
                (R[0, 1] + R[1, 0]) / s,
                (R[0, 2] + R[2, 0]) / s,
            ])
        if R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            return np.array([
                (R[0, 2] - R[2, 0]) / s,
                (R[0, 1] + R[1, 0]) / s,
                0.25 * s,
                (R[1, 2] + R[2, 1]) / s,
            ])
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        return np.array([
            (R[1, 0] - R[0, 1]) / s,
            (R[0, 2] + R[2, 0]) / s,
            (R[1, 2] + R[2, 1]) / s,
            0.25 * s,
        ])

    def apply_pose_offset(
        self,
        data: mujoco.MjData,
        offset_m: tuple[float, float, float],
        quat_wxyz: tuple[float, float, float, float],
    ) -> None:
        """Apply position and rotation offset to fruit in hand frame.

        Translation:  world_offset = R_hand @ offset_m
        Rotation:     R_final = R_hand @ R_offset_hand @ R_hand.T @ R_current

        Writes to free-joint qpos (position + quaternion) and qvel, then
        syncs the support mocap and calls mj_forward.
        """
        offset = np.asarray(offset_m, dtype=np.float64)
        q_offset = np.asarray(quat_wxyz, dtype=np.float64)
        if not np.all(np.isfinite(offset)):
            raise ValueError(f"offset_m contains non-finite values: {offset}")
        if not np.all(np.isfinite(q_offset)):
            raise ValueError(f"quat_wxyz contains non-finite values: {q_offset}")
        norm_q = np.linalg.norm(q_offset)
        if norm_q < 1e-10:
            raise ValueError(f"quat_wxyz is zero or near-zero: norm={norm_q}")
        q_offset = q_offset / norm_q

        qpos_adr = self._fruit_qpos_adr
        dof_adr = self._fruit_dof_adr

        # Current fruit position and quaternion from qpos
        current_pos = data.qpos[qpos_adr:qpos_adr + 3].copy()
        current_quat = data.qpos[qpos_adr + 3:qpos_adr + 7].copy()
        current_quat = current_quat / np.linalg.norm(current_quat)

        # Hand grasp reference site world rotation
        grasp_site_id = self._require(
            mujoco.mjtObj.mjOBJ_SITE, "RH56_grasp_reference"
        )
        R_hand = np.asarray(data.site_xmat[grasp_site_id]).reshape(3, 3)

        # Translation: world offset from hand frame
        world_offset = R_hand @ offset

        # Rotation: R_final = R_hand @ R_offset_hand @ R_hand.T @ R_current
        R_current = self._quat_to_rotmat(current_quat)
        R_offset_hand = self._quat_to_rotmat(q_offset)
        R_final = R_hand @ R_offset_hand @ R_hand.T @ R_current
        final_quat = self._rotmat_to_quat(R_final)
        final_quat = final_quat / np.linalg.norm(final_quat)

        # Write to qpos
        data.qpos[qpos_adr:qpos_adr + 3] = current_pos + world_offset
        data.qpos[qpos_adr + 3:qpos_adr + 7] = final_quat

        # Reset velocity
        data.qvel[dof_adr:dof_adr + 6] = 0.0

        # Update support mocap
        anchor_mocap_id = int(self.model.body_mocapid[self._anchor_body_id])
        if anchor_mocap_id >= 0:
            data.mocap_pos[anchor_mocap_id] = current_pos + world_offset
            data.mocap_quat[anchor_mocap_id] = final_quat

        self._refresh(data)

    def assert_contact_calibration_unchanged(self) -> None:
        pass

    def _refresh(self, data: mujoco.MjData | None) -> None:
        if data is not None:
            # mj_setConst uses qpos from the supplied MjData while rebuilding
            # model constants.  Passing the live episode data would redefine
            # the robot reference configuration at its reset pose and shift
            # Link6 kinematics.  Rebuild from a fresh qpos0 data object, then
            # forward the untouched live state.
            constant_data = mujoco.MjData(self.model)
            mujoco.mj_setConst(self.model, constant_data)
            mujoco.mj_forward(self.model, data)

    def _require(self, object_type: mujoco.mjtObj, name: str) -> int:
        object_id = int(
            mujoco.mj_name2id(self.model, object_type, name)
        )
        if object_id < 0:
            raise ValueError(f"missing MuJoCo object: {name}")
        return object_id

    @staticmethod
    def _info(sample: HandTransferRandomizationSample) -> dict[str, object]:
        """Return a dictionary representation of the randomization sample."""
        return {
            "enabled": sample.enabled,
            "sample_id": sample.fruit.sample_id,
            "mass_kg": sample.fruit.mass_kg,
            "axial_diameter_m": sample.fruit.axial_diameter_m,
            "radial_diameter_m": sample.fruit.radial_diameter_m,
            "fruit_quaternion_wxyz": sample.fruit_quaternion_wxyz,
            "friction_scale": sample.friction_scale,
            "pose_offset_m": sample.pose_offset_m,
            "pose_offset_quat_wxyz": sample.pose_offset_quat_wxyz,
        }
