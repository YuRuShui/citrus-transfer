"""MuJoCo contact diagnostics for the simulated fruit.

This module reads ``mjData.contact`` and ``mj_contactForce`` directly.  It is
used for simulator diagnostics, task transitions and reward computation.
Direct contact measurements are excluded from policy observations.
"""

from __future__ import annotations

from value_records import immutable_record
from typing import Iterable

import mujoco
import numpy as np


CONTACT_CATEGORIES = (
    "rh56_finger",
    "rh56_palm",
    "rm63_or_camera",
    "target_box",
    "table",
    "other",
)

FINGER_ROOT_BODIES = (
    ("little", "RH56_right_little_1"),
    ("ring", "RH56_right_ring_1"),
    ("middle", "RH56_right_middle_1"),
    ("index", "RH56_right_index_1"),
    ("thumb", "RH56_right_thumb_1"),
)


@immutable_record
class FruitContact:
    """One active contact involving the fruit collision geometry."""

    contact_index: int
    counterpart_category: str
    counterpart_part: str
    counterpart_geom_name: str
    counterpart_body_name: str
    position_world_m: tuple[float, float, float]
    normal_on_fruit_world: tuple[float, float, float]
    force_on_fruit_world_N: tuple[float, float, float]
    torque_on_fruit_world_Nm: tuple[float, float, float]
    normal_force_N: float
    tangential_force_N: float
    closing_speed_m_s: float
    axiality: float
    radiality: float


@immutable_record
class FruitContactSnapshot:
    """Instantaneous fruit-contact metrics at one MuJoCo physics state."""

    simulation_time_s: float
    contacts: tuple[FruitContact, ...]
    contact_count: int
    total_normal_force_N: float
    peak_normal_force_N: float
    net_normal_force_world_N: tuple[float, float, float]
    equivalent_compression_force_N: float
    opposition_ratio: float
    axial_component_N: float
    radial_component_N: float
    force_weighted_axiality: float
    max_closing_speed_m_s: float
    normal_force_by_category_N: dict[str, float]
    normal_force_by_finger_N: dict[str, float]


@immutable_record
class FruitContactWindowSummary:
    """Force/time aggregates sampled across one controller or Gym period."""

    duration_s: float
    sample_count: int
    mean_total_normal_force_N: float
    peak_normal_force_N: float
    normal_impulse_N_s: float
    mean_equivalent_compression_force_N: float
    peak_equivalent_compression_force_N: float
    compression_impulse_N_s: float
    max_closing_speed_m_s: float
    contact_time_by_category_s: dict[str, float]
    normal_impulse_by_category_N_s: dict[str, float]
    peak_normal_force_by_category_N: dict[str, float]
    normal_impulse_by_finger_N_s: dict[str, float]
    peak_normal_force_by_finger_N: dict[str, float]


def compression_metrics(
    normal_force_vectors_N: Iterable[Iterable[float]],
) -> tuple[float, float, np.ndarray]:
    """Return an opposing-force compression proxy.

    ``opposition_ratio`` is zero for a single one-sided support force and one
    for exactly balanced opposing forces.  ``equivalent_compression_force_N``
    equals half of the summed force magnitude minus the net force magnitude.
    Thus a 10 N / 8 N opposing pair produces an 8 N compression proxy, while
    fruit resting on one box surface does not look like a squeeze.
    """

    vectors = np.asarray(tuple(normal_force_vectors_N), dtype=np.float64)
    if vectors.size == 0:
        return 0.0, 0.0, np.zeros(3, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError(
            "normal_force_vectors_N must have shape (contact_count, 3)"
        )
    if not np.all(np.isfinite(vectors)):
        raise ValueError("normal_force_vectors_N contains NaN or Inf")

    total_magnitude = float(np.linalg.norm(vectors, axis=1).sum())
    net_force = vectors.sum(axis=0)
    if total_magnitude <= np.finfo(np.float64).eps:
        return 0.0, 0.0, net_force

    net_magnitude = float(np.linalg.norm(net_force))
    opposition_ratio = float(
        np.clip(1.0 - net_magnitude / total_magnitude, 0.0, 1.0)
    )
    equivalent_compression = 0.5 * opposition_ratio * total_magnitude
    return equivalent_compression, opposition_ratio, net_force


class FruitContactAnalyzer:
    """Analyze all MuJoCo contacts involving the configured fruit geoms."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        fruit_body_name: str = "orange",
        fruit_geom_names: tuple[str, ...] = ("orange_outer",),
        axial_axis_local: tuple[float, float, float] = (0.0, 0.0, 1.0),
    ) -> None:
        self.model = model
        self.fruit_body_id = self._require_id(
            mujoco.mjtObj.mjOBJ_BODY, fruit_body_name
        )
        self.fruit_geom_ids = tuple(dict.fromkeys(
            self._require_id(mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in fruit_geom_names
        ))
        for geom_id in self.fruit_geom_ids:
            if not self._body_is_descendant(
                int(model.geom_bodyid[geom_id]), self.fruit_body_id
            ):
                geom_name = self._name(mujoco.mjtObj.mjOBJ_GEOM, geom_id)
                raise ValueError(
                    f"fruit geom {geom_name!r} is not under body "
                    f"{fruit_body_name!r}"
                )

        axial_axis = np.asarray(axial_axis_local, dtype=np.float64)
        if axial_axis.shape != (3,) or not np.all(np.isfinite(axial_axis)):
            raise ValueError("axial_axis_local must be a finite 3-vector")
        axis_norm = float(np.linalg.norm(axial_axis))
        if axis_norm <= np.finfo(np.float64).eps:
            raise ValueError("axial_axis_local must be non-zero")
        self.axial_axis_local = axial_axis / axis_norm

        self._finger_body_ids = tuple(
            (part, self._optional_id(mujoco.mjtObj.mjOBJ_BODY, body_name))
            for part, body_name in FINGER_ROOT_BODIES
        )
        self._hand_body_id = self._optional_id(
            mujoco.mjtObj.mjOBJ_BODY, "RH56_hand"
        )
        self._robot_body_id = self._optional_id(
            mujoco.mjtObj.mjOBJ_BODY, "rm_63_b_base"
        )
        self._target_box_body_id = self._optional_id(
            mujoco.mjtObj.mjOBJ_BODY, "target_box"
        )
        self._table_body_id = self._optional_id(
            mujoco.mjtObj.mjOBJ_BODY, "table"
        )

    def analyze(self, data: mujoco.MjData) -> FruitContactSnapshot:
        """Read instantaneous contacts without modifying simulation state."""

        if data.model is not self.model:
            raise ValueError("data was not created from this analyzer's model")

        fruit_axis_world = (
            np.asarray(data.xmat[self.fruit_body_id], dtype=np.float64).reshape(3, 3)
            @ self.axial_axis_local
        )
        contacts: list[FruitContact] = []
        force_vectors: list[np.ndarray] = []
        force_by_category = {name: 0.0 for name in CONTACT_CATEGORIES}
        force_by_finger = {
            part: 0.0 for part, _ in FINGER_ROOT_BODIES
        }
        axial_component = 0.0
        radial_component = 0.0

        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            fruit_is_geom1 = geom1 in self.fruit_geom_ids
            fruit_is_geom2 = geom2 in self.fruit_geom_ids
            if fruit_is_geom1 == fruit_is_geom2:
                continue

            counterpart_geom_id = geom2 if fruit_is_geom1 else geom1
            counterpart_body_id = int(
                self.model.geom_bodyid[counterpart_geom_id]
            )
            category, part = self.classify_geom(counterpart_geom_id)

            contact_force = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(
                self.model, data, contact_index, contact_force
            )
            normal_force = max(0.0, float(contact_force[0]))
            tangential_force = float(np.linalg.norm(contact_force[1:3]))

            contact_frame = np.asarray(
                contact.frame, dtype=np.float64
            ).reshape(3, 3)
            normal_geom1_to_geom2 = contact_frame[0]
            normal_on_fruit = (
                -normal_geom1_to_geom2
                if fruit_is_geom1
                else normal_geom1_to_geom2
            )
            normal_on_fruit = normal_on_fruit / np.linalg.norm(normal_on_fruit)
            normal_force_vector = normal_force * normal_on_fruit
            force_vectors.append(normal_force_vector)

            # ``mj_contactForce`` is expressed in the contact frame whose
            # rows are the world-space normal/tangent axes.  The reported
            # wrench acts on geom2; reverse it when the fruit is geom1.
            # Keeping this full wrench is essential for grasp diagnostics:
            # tangential friction and condim=4 torsion are not represented by
            # the normal-force-only aggregate used by current diagnostics.
            wrench_sign = -1.0 if fruit_is_geom1 else 1.0
            force_on_fruit_world = wrench_sign * (
                contact_frame.T @ contact_force[:3]
            )
            torque_on_fruit_world = wrench_sign * (
                contact_frame.T @ contact_force[3:]
            )

            contact_position = np.asarray(contact.pos, dtype=np.float64)
            fruit_velocity = self._point_velocity(
                data, contact_position, self.fruit_body_id
            )
            counterpart_velocity = self._point_velocity(
                data, contact_position, counterpart_body_id
            )
            relative_velocity = fruit_velocity - counterpart_velocity
            closing_speed = max(
                0.0, -float(np.dot(relative_velocity, normal_on_fruit))
            )

            axiality = float(
                np.clip(abs(np.dot(normal_on_fruit, fruit_axis_world)), 0.0, 1.0)
            )
            radiality = float(np.sqrt(max(0.0, 1.0 - axiality**2)))
            axial_component += normal_force * axiality
            radial_component += normal_force * radiality
            force_by_category[category] += normal_force
            if category == "rh56_finger":
                force_by_finger[part] += normal_force

            contacts.append(
                FruitContact(
                    contact_index=contact_index,
                    counterpart_category=category,
                    counterpart_part=part,
                    counterpart_geom_name=self._name(
                        mujoco.mjtObj.mjOBJ_GEOM, counterpart_geom_id
                    ),
                    counterpart_body_name=self._name(
                        mujoco.mjtObj.mjOBJ_BODY, counterpart_body_id
                    ),
                    position_world_m=tuple(float(x) for x in contact_position),
                    normal_on_fruit_world=tuple(
                        float(x) for x in normal_on_fruit
                    ),
                    force_on_fruit_world_N=tuple(
                        float(x) for x in force_on_fruit_world
                    ),
                    torque_on_fruit_world_Nm=tuple(
                        float(x) for x in torque_on_fruit_world
                    ),
                    normal_force_N=normal_force,
                    tangential_force_N=tangential_force,
                    closing_speed_m_s=closing_speed,
                    axiality=axiality,
                    radiality=radiality,
                )
            )

        equivalent_compression, opposition_ratio, net_force = (
            compression_metrics(force_vectors)
        )
        total_normal_force = sum(c.normal_force_N for c in contacts)
        peak_normal_force = max(
            (c.normal_force_N for c in contacts), default=0.0
        )
        weighted_axiality = (
            axial_component / total_normal_force
            if total_normal_force > np.finfo(np.float64).eps
            else 0.0
        )

        return FruitContactSnapshot(
            simulation_time_s=float(data.time),
            contacts=tuple(contacts),
            contact_count=len(contacts),
            total_normal_force_N=float(total_normal_force),
            peak_normal_force_N=float(peak_normal_force),
            net_normal_force_world_N=tuple(float(x) for x in net_force),
            equivalent_compression_force_N=float(equivalent_compression),
            opposition_ratio=float(opposition_ratio),
            axial_component_N=float(axial_component),
            radial_component_N=float(radial_component),
            force_weighted_axiality=float(weighted_axiality),
            max_closing_speed_m_s=max(
                (c.closing_speed_m_s for c in contacts), default=0.0
            ),
            normal_force_by_category_N=force_by_category,
            normal_force_by_finger_N=force_by_finger,
        )

    def classify_geom(self, geom_id: int) -> tuple[str, str]:
        """Return ``(category, part)`` for a counterpart geom."""

        if not 0 <= geom_id < self.model.ngeom:
            raise ValueError(f"geom_id out of range: {geom_id}")
        body_id = int(self.model.geom_bodyid[geom_id])

        for part, finger_body_id in self._finger_body_ids:
            if finger_body_id >= 0 and self._body_is_descendant(
                body_id, finger_body_id
            ):
                return "rh56_finger", part
        if self._is_under(body_id, self._hand_body_id):
            return "rh56_palm", "palm"
        if self._is_under(body_id, self._robot_body_id):
            return "rm63_or_camera", "robot"
        if self._is_under(body_id, self._target_box_body_id):
            return "target_box", "target_box"
        if self._is_under(body_id, self._table_body_id):
            return "table", "table"
        return "other", self._name(mujoco.mjtObj.mjOBJ_BODY, body_id)

    def _point_velocity(
        self,
        data: mujoco.MjData,
        position_world: np.ndarray,
        body_id: int,
    ) -> np.ndarray:
        if body_id == 0:
            return np.zeros(3, dtype=np.float64)
        jacobian = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jac(
            self.model,
            data,
            jacobian,
            None,
            position_world,
            body_id,
        )
        return jacobian @ data.qvel

    def _body_is_descendant(self, body_id: int, ancestor_id: int) -> bool:
        current = body_id
        while current >= 0:
            if current == ancestor_id:
                return True
            if current == 0:
                break
            current = int(self.model.body_parentid[current])
        return False

    def _is_under(self, body_id: int, ancestor_id: int) -> bool:
        return ancestor_id >= 0 and self._body_is_descendant(body_id, ancestor_id)

    def _require_id(self, object_type: mujoco.mjtObj, name: str) -> int:
        object_id = self._optional_id(object_type, name)
        if object_id < 0:
            raise ValueError(f"required MuJoCo object not found: {name!r}")
        return object_id

    def _optional_id(self, object_type: mujoco.mjtObj, name: str) -> int:
        return int(mujoco.mj_name2id(self.model, object_type, name))

    def _name(self, object_type: mujoco.mjtObj, object_id: int) -> str:
        name = mujoco.mj_id2name(self.model, object_type, object_id)
        return name if name is not None else f"unnamed_{int(object_id)}"


class FruitContactWindow:
    """Accumulate analyzer snapshots over physical simulation steps."""

    def __init__(self, analyzer: FruitContactAnalyzer) -> None:
        self.analyzer = analyzer
        self.reset()

    def reset(self) -> None:
        self._duration_s = 0.0
        self._sample_count = 0
        self._normal_impulse_N_s = 0.0
        self._compression_impulse_N_s = 0.0
        self._peak_normal_force_N = 0.0
        self._peak_compression_force_N = 0.0
        self._max_closing_speed_m_s = 0.0
        self._contact_time_by_category_s = {
            name: 0.0 for name in CONTACT_CATEGORIES
        }
        self._normal_impulse_by_category_N_s = {
            name: 0.0 for name in CONTACT_CATEGORIES
        }
        self._peak_normal_force_by_category_N = {
            name: 0.0 for name in CONTACT_CATEGORIES
        }
        self._normal_impulse_by_finger_N_s = {
            part: 0.0 for part, _ in FINGER_ROOT_BODIES
        }
        self._peak_normal_force_by_finger_N = {
            part: 0.0 for part, _ in FINGER_ROOT_BODIES
        }

    def sample(
        self,
        data: mujoco.MjData,
        *,
        dt_s: float | None = None,
    ) -> FruitContactSnapshot:
        """Analyze one physics state and integrate it for ``dt_s``."""

        dt = self.analyzer.model.opt.timestep if dt_s is None else float(dt_s)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt_s must be finite and positive")

        snapshot = self.analyzer.analyze(data)
        self._duration_s += dt
        self._sample_count += 1
        self._normal_impulse_N_s += snapshot.total_normal_force_N * dt
        self._compression_impulse_N_s += (
            snapshot.equivalent_compression_force_N * dt
        )
        self._peak_normal_force_N = max(
            self._peak_normal_force_N, snapshot.peak_normal_force_N
        )
        self._peak_compression_force_N = max(
            self._peak_compression_force_N,
            snapshot.equivalent_compression_force_N,
        )
        self._max_closing_speed_m_s = max(
            self._max_closing_speed_m_s, snapshot.max_closing_speed_m_s
        )
        for category, force in snapshot.normal_force_by_category_N.items():
            self._normal_impulse_by_category_N_s[category] += force * dt
            self._peak_normal_force_by_category_N[category] = max(
                self._peak_normal_force_by_category_N[category], force
            )
            if force > 0.0:
                self._contact_time_by_category_s[category] += dt
        for finger, force in snapshot.normal_force_by_finger_N.items():
            self._normal_impulse_by_finger_N_s[finger] += force * dt
            self._peak_normal_force_by_finger_N[finger] = max(
                self._peak_normal_force_by_finger_N[finger], force
            )
        return snapshot

    def summary(self) -> FruitContactWindowSummary:
        duration = self._duration_s
        mean_force = (
            self._normal_impulse_N_s / duration if duration > 0.0 else 0.0
        )
        mean_compression = (
            self._compression_impulse_N_s / duration
            if duration > 0.0
            else 0.0
        )
        return FruitContactWindowSummary(
            duration_s=duration,
            sample_count=self._sample_count,
            mean_total_normal_force_N=mean_force,
            peak_normal_force_N=self._peak_normal_force_N,
            normal_impulse_N_s=self._normal_impulse_N_s,
            mean_equivalent_compression_force_N=mean_compression,
            peak_equivalent_compression_force_N=(
                self._peak_compression_force_N
            ),
            compression_impulse_N_s=self._compression_impulse_N_s,
            max_closing_speed_m_s=self._max_closing_speed_m_s,
            contact_time_by_category_s=dict(
                self._contact_time_by_category_s
            ),
            normal_impulse_by_category_N_s=dict(
                self._normal_impulse_by_category_N_s
            ),
            peak_normal_force_by_category_N=dict(
                self._peak_normal_force_by_category_N
            ),
            normal_impulse_by_finger_N_s=dict(
                self._normal_impulse_by_finger_N_s
            ),
            peak_normal_force_by_finger_N=dict(
                self._peak_normal_force_by_finger_N
            ),
        )
