"""RH56 six-channel virtual force sensing based on ``mjData.cfrc_ext``.

The channel semantics match the real RH56 feedback interface:

- four finger flexion channels project each complete finger's external force
  onto its local pad-normal sensing axis;
- ``thumb_flex`` projects onto the thumb pad-normal axis;
- ``thumb_abd`` projects onto the thumb side-normal axis;
- positive values follow the normal reaction direction during grasping;
- output unit ``gf`` means gram-force, matching the device's "gram" output.

The virtual sensor deliberately exposes no contact position or contact-object
identity. Contacts with fruit, boxes, and the robot itself are all aggregated.
"""

from __future__ import annotations

from value_records import immutable_record
from typing import Final

import mujoco
import numpy as np


N_TO_GF: Final[float] = 1.0 / 0.00980665

# Match the real setangle1/setspeed and force-feedback channel order.
RH56_FORCE_CHANNEL_NAMES: Final[tuple[str, ...]] = (
    "little_flex",
    "ring_flex",
    "middle_flex",
    "index_flex",
    "thumb_flex",
    "thumb_abd",
)

# (body name, local sensing axis, sign). These axes and signs were calibrated
# against the current RH56 MJCF body frames.
RH56_FORCE_SENSOR_CONFIG: Final[
    dict[str, tuple[tuple[str, tuple[float, float, float], float], ...]]
] = {
    "little_flex": (
        ("RH56_right_little_1", (1.0, 0.0, 0.0), -1.0),
        ("RH56_right_little_2", (1.0, 0.0, 0.0), -1.0),
    ),
    "ring_flex": (
        ("RH56_right_ring_1", (1.0, 0.0, 0.0), -1.0),
        ("RH56_right_ring_2", (1.0, 0.0, 0.0), -1.0),
    ),
    "middle_flex": (
        ("RH56_right_middle_1", (1.0, 0.0, 0.0), -1.0),
        ("RH56_right_middle_2", (1.0, 0.0, 0.0), -1.0),
    ),
    "index_flex": (
        ("RH56_right_index_1", (1.0, 0.0, 0.0), -1.0),
        ("RH56_right_index_2", (1.0, 0.0, 0.0), -1.0),
    ),
    "thumb_flex": (
        ("RH56_right_thumb_2", (1.0, 0.0, 0.0), -1.0),
        ("RH56_right_thumb_3", (1.0, 0.0, 0.0), -1.0),
        ("RH56_right_thumb_4", (1.0, 0.0, 0.0), -1.0),
    ),
    "thumb_abd": (
        ("RH56_right_thumb_1", (0.0, 1.0, 0.0), -1.0),
        ("RH56_right_thumb_2", (0.0, 1.0, 0.0), -1.0),
        ("RH56_right_thumb_3", (0.0, 1.0, 0.0), -1.0),
        ("RH56_right_thumb_4", (0.0, 1.0, 0.0), -1.0),
    ),
}


@immutable_record
class _BodyProjection:
    channel_index: int
    local_axis: np.ndarray
    sign: float


def _required_body_id(model: mujoco.MjModel, body_name: str) -> int:
    body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        body_name,
    )
    if body_id < 0:
        raise ValueError(f"Force-sensing body not found: {body_name}")
    return body_id


def _body_axis_world(
    data: mujoco.MjData,
    body_id: int,
    local_axis: np.ndarray,
) -> np.ndarray:
    rotation_world_from_body = data.xmat[body_id].reshape(3, 3)
    axis_world = rotation_world_from_body @ local_axis
    return axis_world / np.linalg.norm(axis_world)


class RH56ForceSensor:
    """Read the six signed RH56 force channels from one MuJoCo model/data pair."""

    channel_names = RH56_FORCE_CHANNEL_NAMES
    unit = "gf"

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        deadband_N: float = 1e-6,
    ) -> None:
        if not np.isfinite(deadband_N) or deadband_N < 0.0:
            raise ValueError("deadband_N must be finite and nonnegative")

        self.model = model
        self.deadband_N = float(deadband_N)
        self._body_projections: dict[int, list[_BodyProjection]] = {}

        for channel_index, channel_name in enumerate(self.channel_names):
            for body_name, local_axis_values, sign in RH56_FORCE_SENSOR_CONFIG[
                channel_name
            ]:
                body_id = _required_body_id(model, body_name)
                local_axis = np.asarray(local_axis_values, dtype=np.float64)
                axis_norm = float(np.linalg.norm(local_axis))
                if not np.isfinite(axis_norm) or axis_norm <= 0.0:
                    raise ValueError(
                        f"Invalid force-sensing axis: {channel_name}/{body_name}"
                    )
                local_axis = local_axis / axis_norm
                self._body_projections.setdefault(body_id, []).append(
                    _BodyProjection(
                        channel_index=channel_index,
                        local_axis=local_axis,
                        sign=float(sign),
                    )
                )

    def read_newtons(self, data: mujoco.MjData) -> np.ndarray:
        """Return six signed channel forces in N, in hardware channel order."""
        if data.model is not self.model:
            raise ValueError("MjData does not match the force sensor model")

        # Refresh cfrc_ext after constraints for the current simulation state.
        mujoco.mj_rnePostConstraint(self.model, data)

        result_N = np.zeros(len(self.channel_names), dtype=np.float64)
        for body_id, projections in self._body_projections.items():
            # MuJoCo spatial force layout is [torque(3), force(3)].
            force_world_N = np.asarray(data.cfrc_ext[body_id, 3:6])
            for projection in projections:
                axis_world = _body_axis_world(
                    data,
                    body_id,
                    projection.local_axis,
                )
                result_N[projection.channel_index] += (
                    projection.sign * float(np.dot(force_world_N, axis_world))
                )

        result_N[np.abs(result_N) < self.deadband_N] = 0.0
        if not np.all(np.isfinite(result_N)):
            raise RuntimeError("Nonfinite RH56 force feedback")
        return result_N

    def read_gf(self, data: mujoco.MjData) -> np.ndarray:
        """Return six signed channel forces in gf (hardware reports "grams")."""
        return self.read_newtons(data) * N_TO_GF

    def read_dict_gf(self, data: mujoco.MjData) -> dict[str, float]:
        values = self.read_gf(data)
        return {
            name: float(value)
            for name, value in zip(self.channel_names, values)
        }


def read_virtual_hand_sensors_by_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    output_unit: str = "gf",
    deadband_N: float = 1e-6,
) -> dict[str, float]:
    """Compatibility wrapper for the original standalone sensing function."""
    sensor = RH56ForceSensor(model, deadband_N=deadband_N)
    if output_unit == "gf":
        values = sensor.read_gf(data)
    elif output_unit == "N":
        values = sensor.read_newtons(data)
    else:
        raise ValueError("output_unit must be 'gf' or 'N'")
    return {
        name: float(value)
        for name, value in zip(sensor.channel_names, values)
    }


def _run_viewer_demo() -> None:
    import argparse

    import mujoco.viewer

    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", default="scene.xml")
    parser.add_argument("--print-every", type=int, default=100)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    sensor = RH56ForceSensor(model)
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        step = 0
        while viewer.is_running():
            mujoco.mj_step(model, data)
            if step % args.print_every == 0:
                values = sensor.read_dict_gf(data)
                print(f"\nstep = {step}")
                for name in sensor.channel_names:
                    print(f"{name:15s}: {values[name]: .6f} gf")
            viewer.sync()
            step += 1


if __name__ == "__main__":
    _run_viewer_demo()
