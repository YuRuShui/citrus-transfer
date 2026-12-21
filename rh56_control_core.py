"""Low-level RM63-B and RH56 actuator control primitives.

RH56 public angle commands use integer raw units. RM63-B joint commands use
degrees at the public controller boundary and radians inside MuJoCo.
"""

from __future__ import annotations

import math
import warnings
from value_records import immutable_record
from typing import Dict, Mapping, Optional, Sequence

import mujoco
import numpy as np


# ============================================================
# 1. Command data
# ============================================================

@immutable_record
class HandMotionCommand:
    """Raw-angle command for one RH56 actuator."""

    speed: int
    target_raw: int
    initial_raw: Optional[int] = None
    # Time since the start of grasping.
    start_time: float = 0.0


@immutable_record
class ArmMotionCommand:
    """
    Arm position command.

    target_deg:
        Map MJCF joint names to target angles in degrees.
        A command can address any subset of the six joints.
    start_time:
        Delay from entry into the current arm phase.
        Commands with the same start time are issued in the same physics step.
    """

    target_deg: Mapping[str, float]
    start_time: float = 0.0
    name: str = "arm_pose"


# -------------------- Initial pose --------------------

ARM_INITIAL_DEG: dict[str, float] = {
    "rm_63_b_joint1": 0.0, # Initial joint angle in degrees.
    "rm_63_b_joint2": -20.0, # 60
    "rm_63_b_joint3": -60.0, # -160
    "rm_63_b_joint4": -175.0, # -5
    "rm_63_b_joint5": 95.0, # 30
    "rm_63_b_joint6": -270.0, # -265
}
ARM_INITIAL_NUMERIC_NAME = "arm_initial_joint_deg"


# The initial_raw values define the deterministic open-hand reset pose. The
# remaining fields are retained because the speed controller consumes the same
# command data structure.
HAND_GRASP_COMMANDS: dict[str, HandMotionCommand] = {
    "RH56_thumb_abd": HandMotionCommand(
        speed=550,
        initial_raw=0,
        target_raw=100,
        start_time=1.0,
    ),
    "RH56_thumb_flex": HandMotionCommand(
        speed=550,
        initial_raw=0,
        target_raw=100,
        start_time=5.0,
    ),
    "RH56_index_flex": HandMotionCommand(
        speed=550,
        initial_raw=0,
        target_raw=1000,
        start_time=5.0,
    ),
    "RH56_middle_flex": HandMotionCommand(
        speed=550,
        initial_raw=0,
        target_raw=1000,
        start_time=5.0,
    ),
    "RH56_ring_flex": HandMotionCommand(
        speed=550,
        initial_raw=0,
        target_raw=1000,
        start_time=5.0,
    ),
    "RH56_little_flex": HandMotionCommand(
        speed=550,
        initial_raw=0,
        target_raw=1000,
        start_time=5.0,
    ),
}


# -------------------- Rendering defaults --------------------
CAM_WIDTH = 750
CAM_HEIGHT = 450
RENDER_FOCUS_BODY_NAME = "rm_63_b_base"


# RM63-B settling criteria

ARM_POSITION_TOLERANCE_DEG = 0.50
ARM_VELOCITY_TOLERANCE_DEG_S = 1.0
ARM_SETTLE_HOLD_TIME_S = 0.20
ARM_COMMAND_TIMEOUT_S = 40.0


# Hand actuators, drive joints and raw target ranges

# ============================================================

  

@immutable_record

class ActuatorSpec:

    joint_name: str

    raw_min: int

    raw_max: int

  

ACTUATOR_SPECS: Dict[str, ActuatorSpec] = {

    "RH56_thumb_abd": ActuatorSpec(

        joint_name="RH56_right_thumb_1_joint",

        raw_min=0,

        raw_max=890,

    ),

    "RH56_thumb_flex": ActuatorSpec(

        joint_name="RH56_right_thumb_2_joint",

        raw_min=0,

        raw_max=1000,

    ),

    "RH56_index_flex": ActuatorSpec(

        joint_name="RH56_right_index_1_joint",

        raw_min=0,

        raw_max=1000,

    ),

    "RH56_middle_flex": ActuatorSpec(

        joint_name="RH56_right_middle_1_joint",

        raw_min=0,

        raw_max=1000,

    ),

    "RH56_ring_flex": ActuatorSpec(

        joint_name="RH56_right_ring_1_joint",

        raw_min=0,

        raw_max=1000,

    ),

    "RH56_little_flex": ActuatorSpec(

        joint_name="RH56_right_little_1_joint",

        raw_min=0,

        raw_max=1000,

    ),

}

  

# Actuator order for the six-channel setangle1 interface.

SETANGLE1_ORDER = (

    "RH56_little_flex",

    "RH56_ring_flex",

    "RH56_middle_flex",

    "RH56_index_flex",

    "RH56_thumb_flex",

    "RH56_thumb_abd",

)

# Feedback labels follow the device setangle1/get_actangle order.
GET_ACTANGLE_CHANNEL_NAMES = (
    "little",
    "ring",
    "middle",
    "index",
    "thumb_flex",
    "thumb_abd",
)

  

# Initialize coupled joints from the MJCF equality polynomials.

# This avoids a transient correction at startup.

FOUR_FINGER_MIMIC_RATIO = 1.1869699764929926

THUMB_3_TO_2_RATIO = 1.159256280600676

THUMB_4_TO_3_RATIO = 0.7100111396009517

  
  

# ============================================================



# Measured mean travel time for each speed setting

# ============================================================

  

SPEED_POINTS = np.array(

    [

        50, 100, 150, 200, 250,

        300, 350, 400, 450, 500,

        550, 600, 650, 700, 750,

        800, 850, 900, 950, 1000,

    ],

    dtype=float,

)

  

FULL_STROKE_TIMES_S = {

    "RH56_index_flex": {

        "close": np.array([

            7.09146, 3.49529, 2.36741, 1.76535, 1.41923,

            1.17722, 1.02338, 0.92730, 0.82135, 0.71281,

            0.66929, 0.62953, 0.58951, 0.55136, 0.50723,

            0.49932, 0.49936, 0.49936, 0.51147, 0.57729,

        ], dtype=float),

        "open": np.array([

            6.92119, 3.47946, 2.29526, 1.75755, 1.41744,

            1.18937, 1.03324, 0.88516, 0.80934, 0.72952,

            0.65922, 0.61140, 0.58339, 0.52918, 0.50348,

            0.47136, 0.46145, 0.46123, 0.45922, 0.56145,

        ], dtype=float),

    },

    "RH56_middle_flex": {

        "close": np.array([

            7.09953, 3.53147, 2.38741, 1.78742, 1.43132,

            1.20931, 1.02740, 0.93341, 0.81328, 0.73943,

            0.67549, 0.62145, 0.58556, 0.54938, 0.50952,

            0.51547, 0.51741, 0.53574, 0.51753, 0.61172,

        ], dtype=float),

        "open": np.array([

            6.90318, 3.49530, 2.32143, 1.74718, 1.42532,

            1.18541, 1.02336, 0.89509, 0.79329, 0.72917,

            0.66128, 0.61129, 0.57123, 0.53117, 0.49534,

            0.46317, 0.46715, 0.46937, 0.46933, 0.56528,

        ], dtype=float),

    },

    "RH56_ring_flex": {

        "close": np.array([

            7.04336, 3.59936, 2.40343, 1.82146, 1.46746,

            1.22347, 1.06587, 0.92162, 0.81950, 0.74147,

            0.68547, 0.63177, 0.59149, 0.55168, 0.51348,

            0.51753, 0.52948, 0.52171, 0.51780, 0.60374,

        ], dtype=float),

        "open": np.array([

            6.87132, 3.50536, 2.33335, 1.77145, 1.42546,

            1.19328, 1.01133, 0.88720, 0.81320, 0.73937,

            0.67530, 0.60726, 0.58326, 0.53541, 0.49925,

            0.48947, 0.47912, 0.48131, 0.48124, 0.54314,

        ], dtype=float),

    },

    "RH56_little_flex": {

        "close": np.array([

            7.23167, 3.58362, 2.42366, 1.83369, 1.47562,

            1.22549, 1.05956, 0.94163, 0.84979, 0.74755,

            0.69971, 0.63974, 0.58747, 0.56370, 0.54364,

            0.52757, 0.53371, 0.51972, 0.52965, 0.61151,

        ], dtype=float),

        "open": np.array([

            6.96939, 3.51936, 2.30735, 1.74530, 1.41321,

            1.17115, 0.99514, 0.89121, 0.81540, 0.73325,

            0.67525, 0.60126, 0.57540, 0.53323, 0.51336,

            0.49164, 0.48531, 0.48317, 0.48745, 0.53728,

        ], dtype=float),

    },

    "RH56_thumb_abd": {

        "close": np.array([

            7.02943, 3.52150, 2.35564, 1.77353, 1.45556,

            1.17743, 1.02761, 0.89750, 0.81350, 0.73357,

            0.66161, 0.61556, 0.56349, 0.51939, 0.53160,

            0.52951, 0.53146, 0.52940, 0.53144, 0.58577,

        ], dtype=float),

        "open": np.array([

            7.08549, 3.55347, 2.37744, 1.78944, 1.44028,

            1.21040, 1.03556, 0.90341, 0.81034, 0.73338,

            0.67463, 0.61940, 0.57941, 0.55420, 0.53447,

            0.54706, 0.54804, 0.54595, 0.54006, 0.60560,

        ], dtype=float),

    },

    "RH56_thumb_flex": {

        "close": np.array([

            7.06532, 3.54958, 2.35963, 1.78743, 1.43547,

            1.18341, 1.01949, 0.90746, 0.79542, 0.72739,

            0.66949, 0.61745, 0.57732, 0.57550, 0.57944,

            0.58325, 0.58550, 0.57142, 0.58128, 0.65352,

        ], dtype=float),

        "open": np.array([

            6.99365, 3.42944, 2.39146, 1.81546, 1.57403,

            1.18610, 0.99927, 0.90961, 0.78931, 0.73590,

            0.68027, 0.60340, 0.60617, 0.57749, 0.57740,

            0.58562, 0.60310, 0.56530, 0.56529, 0.60976,

        ], dtype=float),

    },

}

  
  

# ============================================================



# Utilities

# ============================================================

  

def require_integer(value: object, field_name: str) -> int:

    """Accept integers and integer-valued finite floats."""

    try:

        numeric = float(value)

    except (TypeError, ValueError) as exc:

        raise ValueError(f"{field_name} must be an integer") from exc

  

    if not np.isfinite(numeric) or not numeric.is_integer():

        raise ValueError(f"{field_name} must be a finite integer, got {value!r}")

    return int(numeric)

  
  

def validate_actuator_name(name: str) -> str:

    if name not in ACTUATOR_SPECS:

        raise KeyError(

            f"Unknown actuator {name!r}. Expected an MJCF actuator name: "

            f"{list(ACTUATOR_SPECS.keys())}"

        )

    return name

  
  

def validate_calibration_tables() -> None:

    expected_shape = SPEED_POINTS.shape

    for actuator_name in ACTUATOR_SPECS:

        if actuator_name not in FULL_STROKE_TIMES_S:

            raise ValueError(f"Missing timing calibration for {actuator_name}")

        for direction in ("close", "open"):

            values = FULL_STROKE_TIMES_S[actuator_name][direction]

            if values.shape != expected_shape:

                raise ValueError(

                    f"Invalid timing array length for {actuator_name}/{direction}: "

                    f"{values.shape}, expected {expected_shape}"

                )

            if not np.all(np.isfinite(values)) or np.any(values <= 0.0):

                raise ValueError(f"Invalid travel time for {actuator_name}/{direction}")

  
  

def get_actuator_q_limits(

    model: mujoco.MjModel,

    actuator_name: str,

) -> tuple[float, float]:

    aid = mujoco.mj_name2id(

        model,

        mujoco.mjtObj.mjOBJ_ACTUATOR,

        actuator_name,

    )

    if aid == -1:

        raise RuntimeError(f"Actuator not found: {actuator_name}")

  

    q_min = float(model.actuator_ctrlrange[aid, 0])

    q_max = float(model.actuator_ctrlrange[aid, 1])

  

    if not np.isfinite(q_min) or not np.isfinite(q_max) or q_max <= q_min:

        raise RuntimeError(

            f"Invalid control range for {actuator_name}: "

            f"[{q_min}, {q_max}]"

        )

    return q_min, q_max

  
  

def set_init_state(

    model: mujoco.MjModel,

    data: mujoco.MjData,

    joint_angles: Optional[dict[str, float]] = None,

    actuator_ctrls: Optional[dict[str, float]] = None,

    sync_position_actuators: bool = True,

) -> None:

    """Set initial joint angles and synchronize the position actuator targets."""

  

    if joint_angles:

        for name, angle in joint_angles.items():

            joint_id = mujoco.mj_name2id(

                model,

                mujoco.mjtObj.mjOBJ_JOINT,

                name,

            )

            if joint_id == -1:

                print(f"Joint not found: {name}")

                continue

  

            joint_type = model.jnt_type[joint_id]

            if joint_type not in (

                mujoco.mjtJoint.mjJNT_HINGE,

                mujoco.mjtJoint.mjJNT_SLIDE,

            ):

                raise ValueError(

                    f"Joint {name} is not a single-axis hinge or slide "

                    "and cannot be initialized with a scalar"

                )

  

            qpos_address = int(model.jnt_qposadr[joint_id])

            data.qpos[qpos_address] = float(angle)

  

    if actuator_ctrls is not None:

        for name, value in actuator_ctrls.items():

            actuator_id = mujoco.mj_name2id(

                model,

                mujoco.mjtObj.mjOBJ_ACTUATOR,

                name,

            )

            if actuator_id == -1:

                print(f"Actuator not found: {name}")

                continue

            q_min, q_max = get_actuator_q_limits(model, name)

            data.ctrl[actuator_id] = np.clip(value, q_min, q_max)

  

    elif sync_position_actuators:

        for actuator_id in range(model.nu):

            if (

                model.actuator_trntype[actuator_id]

                != mujoco.mjtTrn.mjTRN_JOINT

            ):

                continue

  

            joint_id = int(model.actuator_trnid[actuator_id, 0])

            if joint_id < 0:

                continue

  

            joint_type = model.jnt_type[joint_id]

            if joint_type not in (

                mujoco.mjtJoint.mjJNT_HINGE,

                mujoco.mjtJoint.mjJNT_SLIDE,

            ):

                continue

  

            qpos_address = int(model.jnt_qposadr[joint_id])

            ctrl_value = float(data.qpos[qpos_address])

  

            ctrl_min = float(model.actuator_ctrlrange[actuator_id, 0])

            ctrl_max = float(model.actuator_ctrlrange[actuator_id, 1])

            data.ctrl[actuator_id] = np.clip(

                ctrl_value,

                ctrl_min,

                ctrl_max,

            )

  

    mujoco.mj_forward(model, data)

    print("Initial joint positions and actuator targets synchronized.")

  
  

def print_actuator_servo_parameters(model: mujoco.MjModel) -> None:

    """Print the gains and control ranges of the six hand position actuators."""

  

    print("RH56 position actuator settings")

    for actuator_name, spec in ACTUATOR_SPECS.items():

        aid = mujoco.mj_name2id(

            model,

            mujoco.mjtObj.mjOBJ_ACTUATOR,

            actuator_name,

        )

        if aid == -1:

            print(f"Missing actuator: {actuator_name}")

            continue

  

        kp = float(model.actuator_gainprm[aid, 0])

        # Compiled position actuators typically store -kv in biasprm[2].

        kv = -float(model.actuator_biasprm[aid, 2])

        q_min = float(model.actuator_ctrlrange[aid, 0])

        q_max = float(model.actuator_ctrlrange[aid, 1])

  

        print(

            f"actuator={actuator_name:20s} | "

            f"kp={kp:.6f} | kv={kv:.6f} | "

            f"ctrlrange=[{q_min:.6f}, {q_max:.6f}]"

        )

    print("===========================================\n")

  
  

# ============================================================

# Speed-limited position reference for one actuator

# ============================================================

  

class ActuatorSpeedController:

    """

    Track a raw position target using the RH56 speed command.

  

    Speed calibration:

        Measure the time T for a full stroke.

        Calculate angular speed as joint range divided by T.

        Interpolate angular speed between measured speed settings.

        Limit the reference increment per physics step to angular speed times dt.

    """

  

    def __init__(

        self,

        model: mujoco.MjModel,

        data: mujoco.MjData,

        actuator_name: str,

    ) -> None:

        self.model = model

        self.data = data

        self.actuator_name = validate_actuator_name(actuator_name)

        self.spec = ACTUATOR_SPECS[self.actuator_name]

  

        self.joint_id = mujoco.mj_name2id(

            model,

            mujoco.mjtObj.mjOBJ_JOINT,

            self.spec.joint_name,

        )

        self.actuator_id = mujoco.mj_name2id(

            model,

            mujoco.mjtObj.mjOBJ_ACTUATOR,

            self.actuator_name,

        )

  

        if self.joint_id == -1:

            raise RuntimeError(f"Joint not found: {self.spec.joint_name}")

        if self.actuator_id == -1:

            raise RuntimeError(f"Actuator not found: {self.actuator_name}")

  

        self.qpos_address = int(model.jnt_qposadr[self.joint_id])

  

        self.q_min = float(model.actuator_ctrlrange[self.actuator_id, 0])

        self.q_max = float(model.actuator_ctrlrange[self.actuator_id, 1])

        self.q_span = self.q_max - self.q_min

  

        if self.q_span <= 0.0:

            raise RuntimeError(

                f"Invalid control range for {self.actuator_name}: "

                f"[{self.q_min}, {self.q_max}]"

            )

  

        self.speed_cmd = 0.0

        self.q_ref = float(

            np.clip(

                data.ctrl[self.actuator_id],

                self.q_min,

                self.q_max,

            )

        )

        self.q_target = self.q_ref

  

        self.active = False

        self.direction: Optional[str] = None

        self.angular_velocity = 0.0

        self.elapsed_motion_time = 0.0

        self.expected_motion_time = 0.0

        self.start_q_ref = self.q_ref

  

    def set_speed(self, speed_cmd: int) -> None:

        speed_cmd = require_integer(speed_cmd, f"{self.actuator_name}.speed")

        if not 0 <= speed_cmd <= 1000:

            raise ValueError(

                f"{self.actuator_name}: speed must be in [0, 1000], got {speed_cmd}"

            )

  

        if 0.0 < speed_cmd < SPEED_POINTS[0]:

            warnings.warn(

                f"{self.actuator_name}: speed {speed_cmd} lies in the unmeasured range "

                "[1, 49]. Interpolating between zero and the measured speed at 50.",

                RuntimeWarning,

                stacklevel=2,

            )

  

        self.speed_cmd = speed_cmd

  

    def get_angular_velocity(

        self,

        direction: str,

        speed_cmd: Optional[float] = None,

    ) -> float:

        if direction not in ("close", "open"):

            raise ValueError("Direction must be 'close' or 'open'")

  

        speed = self.speed_cmd if speed_cmd is None else float(speed_cmd)

        speed = float(np.clip(speed, 0.0, 1000.0))

  

        if speed <= 0.0:

            return 0.0

  

        full_times = FULL_STROKE_TIMES_S[

            self.actuator_name

        ][direction]

  

        measured_velocities = self.q_span / full_times

  

        # A zero command gives zero reference velocity.

        # Interpolate between the measurements at commands 50 through 1000.

        interpolation_speeds = np.concatenate(

            ([0.0], SPEED_POINTS)

        )

        interpolation_velocities = np.concatenate(

            ([0.0], measured_velocities)

        )

  

        return float(

            np.interp(

                speed,

                interpolation_speeds,

                interpolation_velocities,

            )

        )

  

    def get_fullstroke_time(

        self,

        direction: str,

        speed_cmd: Optional[float] = None,

    ) -> float:

        velocity = self.get_angular_velocity(direction, speed_cmd)

        if velocity <= 0.0:

            return np.inf

        return self.q_span / velocity

  

    def raw_to_q(self, raw_value: int) -> float:

        raw = require_integer(raw_value, f"{self.actuator_name}.raw")

        if not self.spec.raw_min <= raw <= self.spec.raw_max:

            raise ValueError(

                f"{self.actuator_name}: raw target must fall within "

                f"[{self.spec.raw_min}, {self.spec.raw_max}], got {raw}"

            )

        ratio = (

            (raw - self.spec.raw_min)

            / (self.spec.raw_max - self.spec.raw_min)

        )

        return self.q_min + ratio * self.q_span

  

    def q_to_raw(self, q_value: float) -> float:

        """Convert a joint or reference position to raw units for display."""

        q = float(np.clip(q_value, self.q_min, self.q_max))

        ratio = (q - self.q_min) / self.q_span

        return self.spec.raw_min + ratio * (

            self.spec.raw_max - self.spec.raw_min

        )

  

    def set_target_raw(self, raw_target: int) -> None:

        self._set_target_qpos(self.raw_to_q(raw_target))

  

    def _set_target_qpos(self, target_qpos: float) -> None:

        target = float(target_qpos)

        if not np.isfinite(target):

            raise ValueError("target_qpos must be finite")

  

        clipped = float(np.clip(target, self.q_min, self.q_max))

        if not np.isclose(clipped, target, rtol=0.0, atol=1e-12):

            warnings.warn(

                f"{self.actuator_name}: target {target:.6f} exceeds "

                f"[{self.q_min:.6f}, {self.q_max:.6f}], "

                f"clipped to {clipped:.6f}",

                RuntimeWarning,

                stacklevel=2,

            )

  

        self.q_target = clipped

        self.start_q_ref = self.q_ref

        error = self.q_target - self.q_ref

  

        self.elapsed_motion_time = 0.0

  

        if abs(error) <= 1e-12:

            self.active = False

            self.direction = None

            self.angular_velocity = 0.0

            self.expected_motion_time = 0.0

            self.data.ctrl[self.actuator_id] = self.q_target

            return

  

        if self.speed_cmd <= 0.0:

            raise ValueError(

                f"{self.actuator_name}: speed_cmd={self.speed_cmd}. "

                "Cannot execute a nonzero displacement"

            )

  

        self.direction = "close" if error > 0.0 else "open"

        self.angular_velocity = self.get_angular_velocity(

            self.direction,

            self.speed_cmd,

        )

  

        if self.angular_velocity <= 0.0:

            raise RuntimeError(

                f"{self.actuator_name}: invalid computed angular speed"

            )

  

        self.expected_motion_time = abs(error) / self.angular_velocity

        self.active = True

  

    def update(self, simulation_dt: float) -> bool:

        """Advance one physics step and report completion of the reference trajectory."""

  

        if not self.active:

            # Hold the current reference at each step.

            self.data.ctrl[self.actuator_id] = self.q_ref

            return False

  

        error = self.q_target - self.q_ref

        max_step = self.angular_velocity * float(simulation_dt)

        self.elapsed_motion_time += float(simulation_dt)

  

        if abs(error) <= max_step:

            self.q_ref = self.q_target

            self.active = False

            just_finished = True

        else:

            self.q_ref += np.sign(error) * max_step

            just_finished = False

  

        self.data.ctrl[self.actuator_id] = self.q_ref

        return just_finished

  

    def get_actual_qpos(self) -> float:

        return float(self.data.qpos[self.qpos_address])

    def stop_and_hold(self) -> None:
        """
        Stop the speed-limited trajectory and hold the measured joint position.

        Used when execution stops or fails.
        """

        hold_q = float(
            np.clip(
                self.get_actual_qpos(),
                self.q_min,
                self.q_max,
            )
        )
        self.q_ref = hold_q
        self.q_target = hold_q
        self.start_q_ref = hold_q
        self.active = False
        self.direction = None
        self.angular_velocity = 0.0
        self.expected_motion_time = 0.0
        self.data.ctrl[self.actuator_id] = hold_q

  
  

# ============================================================

# Six-actuator hand controller

# ============================================================

  

class RH56HandSpeedController:

    def __init__(

        self,

        model: mujoco.MjModel,

        data: mujoco.MjData,

    ) -> None:

        self.controllers = {

            actuator_name: ActuatorSpeedController(

                model,

                data,

                actuator_name,

            )

            for actuator_name in ACTUATOR_SPECS

        }

  

    def controller(self, actuator_name: str) -> ActuatorSpeedController:

        return self.controllers[validate_actuator_name(actuator_name)]

  

    def set_speed(self, actuator_name: str, speed_cmd: int) -> None:

        self.controller(actuator_name).set_speed(speed_cmd)

  

    def move_to_raw(self, actuator_name: str, raw_target: int) -> None:

        self.controller(actuator_name).set_target_raw(raw_target)

  

    def setspeed(

        self,

        little: int,

        ring: int,

        middle: int,

        index: int,

        thumb_flex: int,

        thumb_abd: int,

    ) -> None:

        """Set six actuator speeds in RH56 device order."""

        values = (little, ring, middle, index, thumb_flex, thumb_abd)

        for actuator_name, speed in zip(SETANGLE1_ORDER, values):

            self.set_speed(actuator_name, speed)

  

    def setangle1(

        self,

        little: int,

        ring: int,

        middle: int,

        index: int,

        thumb_flex: int,

        thumb_abd: int,

    ) -> None:

        """Set six integer raw targets in RH56 device order."""

        values = (little, ring, middle, index, thumb_flex, thumb_abd)

        for actuator_name, raw_target in zip(SETANGLE1_ORDER, values):

            self.move_to_raw(actuator_name, raw_target)

    def get_actangle(self) -> tuple[int, ...]:
        """
        Read the six active joint positions in RH56 order.

        Reading qpos leaves actuator targets and speeds unchanged.
        Convert to raw units and round to the nearest integer.
        """

        values: list[int] = []
        for actuator_name in SETANGLE1_ORDER:
            controller = self.controller(actuator_name)
            continuous_raw = controller.q_to_raw(
                controller.get_actual_qpos()
            )
            rounded_raw = int(np.floor(continuous_raw + 0.5))
            values.append(
                int(
                    np.clip(
                        rounded_raw,
                        controller.spec.raw_min,
                        controller.spec.raw_max,
                    )
                )
            )
        if len(values) != 6:
            raise RuntimeError(
                f"Unexpected get_actangle channel count: {len(values)}, expected 6"
            )
        return tuple(values)

  

    def update_all(self, simulation_dt: float) -> list[str]:

        just_finished: list[str] = []

        for actuator_name, controller in self.controllers.items():

            if controller.update(simulation_dt):

                just_finished.append(actuator_name)

        return just_finished

    def stop_all_and_hold(self) -> None:
        """Stop active references and hold each joint at its measured position."""

        for controller in self.controllers.values():
            controller.stop_and_hold()

  
  

# ============================================================




# ============================================================
# 7. RM63-B position controller
# ============================================================

ARM_JOINT_TO_ACTUATOR: dict[str, str] = {
    "rm_63_b_joint1": "Joint_1",
    "rm_63_b_joint2": "Joint_2",
    "rm_63_b_joint3": "Joint_3",
    "rm_63_b_joint4": "Joint_4",
    "rm_63_b_joint5": "Joint_5",
    "rm_63_b_joint6": "Joint_6",
}


class ArmPositionController:
    """
    Position actuator controller for the six RM63-B joints.

    Convert target angles from degrees to radians before writing actuator targets.
    Arm motion depends on the MJCF gains, loads, actuator force limits
    and simulated dynamics.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
    ) -> None:
        self.model = model
        self.data = data

        self.joint_ids: dict[str, int] = {}
        self.qpos_addresses: dict[str, int] = {}
        self.dof_addresses: dict[str, int] = {}
        self.actuator_ids: dict[str, int] = {}

        for joint_name, actuator_name in ARM_JOINT_TO_ACTUATOR.items():
            joint_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_name,
            )
            actuator_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                actuator_name,
            )
            if joint_id == -1:
                raise RuntimeError(
                    f"Arm joint not found: {joint_name}"
                )
            if actuator_id == -1:
                raise RuntimeError(
                    f"Arm actuator not found: {actuator_name}"
                )

            self.joint_ids[joint_name] = joint_id
            self.qpos_addresses[joint_name] = int(
                model.jnt_qposadr[joint_id]
            )
            self.dof_addresses[joint_name] = int(
                model.jnt_dofadr[joint_id]
            )
            self.actuator_ids[joint_name] = actuator_id

        self.target_rad: dict[str, float] = {
            joint_name: float(
                data.qpos[self.qpos_addresses[joint_name]]
            )
            for joint_name in ARM_JOINT_TO_ACTUATOR
        }

        self.active = False
        self.settled = True
        self.inside_since: Optional[float] = None
        self.command_start_time: Optional[float] = None
        self.last_command_name = "initial_hold"

        self.max_error_rad = 0.0
        self.max_speed_rad_s = 0.0

    def _validate_target_deg(
        self,
        joint_name: str,
        target_deg: float,
    ) -> float:
        if joint_name not in ARM_JOINT_TO_ACTUATOR:
            raise KeyError(
                f"Unknown arm joint {joint_name!r}. "
                f"Expected one of {list(ARM_JOINT_TO_ACTUATOR)}"
            )

        value_deg = float(target_deg)
        if not np.isfinite(value_deg):
            raise ValueError(
                f"Target angle for {joint_name} must be finite"
            )

        target_rad = math.radians(value_deg)
        joint_id = self.joint_ids[joint_name]
        q_min = float(self.model.jnt_range[joint_id, 0])
        q_max = float(self.model.jnt_range[joint_id, 1])

        if not q_min <= target_rad <= q_max:
            raise ValueError(
                f"{joint_name}: target {value_deg:.3f} deg "
                f"({target_rad:.6f} rad) exceeds the joint range "
                f"[{q_min:.6f},{q_max:.6f}]rad "
                f"([{math.degrees(q_min):.2f},"
                f"{math.degrees(q_max):.2f}]deg)"
            )

        actuator_id = self.actuator_ids[joint_name]
        ctrl_min = float(
            self.model.actuator_ctrlrange[actuator_id, 0]
        )
        ctrl_max = float(
            self.model.actuator_ctrlrange[actuator_id, 1]
        )
        if not ctrl_min <= target_rad <= ctrl_max:
            raise ValueError(
                f"{joint_name}: target exceeds actuator control range "
                f"[{ctrl_min:.6f},{ctrl_max:.6f}]rad"
            )

        return target_rad

    def command_deg(
        self,
        command: ArmMotionCommand,
        simulation_time: float,
        *,
        emit_log: bool = True,
    ) -> None:
        if not command.target_deg:
            raise ValueError(
                f"Arm command {command.name!r} has no joint targets"
            )

        new_targets: dict[str, float] = {}
        for joint_name, target_deg in command.target_deg.items():
            new_targets[joint_name] = self._validate_target_deg(
                joint_name,
                target_deg,
            )

        # Other joints hold their previous targets.
        self.target_rad.update(new_targets)

        self.active = True
        self.settled = False
        self.inside_since = None
        self.command_start_time = float(simulation_time)
        self.last_command_name = command.name

        self.update()

        if emit_log:
            target_text = ", ".join(
                f"{name}={math.degrees(value):.2f}deg"
                for name, value in new_targets.items()
            )
            print(
                "Arm command issued: "
                f"t={simulation_time:.3f}s | "
                f"name={command.name} | {target_text}"
            )

    def update(self) -> None:
        """Reapply the arm targets each step to maintain the commanded posture."""

        for joint_name, target in self.target_rad.items():
            actuator_id = self.actuator_ids[joint_name]
            self.data.ctrl[actuator_id] = target

    def observe(self, simulation_time: float) -> None:
        if not self.active:
            return

        errors = []
        speeds = []

        for joint_name, target in self.target_rad.items():
            qpos = float(
                self.data.qpos[
                    self.qpos_addresses[joint_name]
                ]
            )
            qvel = float(
                self.data.qvel[
                    self.dof_addresses[joint_name]
                ]
            )
            errors.append(abs(target - qpos))
            speeds.append(abs(qvel))

        self.max_error_rad = max(errors, default=0.0)
        self.max_speed_rad_s = max(speeds, default=0.0)

        position_ok = (
            self.max_error_rad
            <= math.radians(ARM_POSITION_TOLERANCE_DEG)
        )
        velocity_ok = (
            self.max_speed_rad_s
            <= math.radians(
                ARM_VELOCITY_TOLERANCE_DEG_S
            )
        )

        if position_ok and velocity_ok:
            if self.inside_since is None:
                self.inside_since = float(simulation_time)
            elif (
                simulation_time - self.inside_since
                >= ARM_SETTLE_HOLD_TIME_S
            ):
                self.active = False
                self.settled = True
                elapsed = (
                    simulation_time
                    - self.command_start_time
                    if self.command_start_time is not None
                    else 0.0
                )
                print(
                    "Arm settled: "
                    f"t={simulation_time:.3f}s | "
                    f"name={self.last_command_name} | "
                    f"elapsed={elapsed:.3f}s | "
                    f"max_error="
                    f"{math.degrees(self.max_error_rad):.4f}deg | "
                    f"max_speed="
                    f"{math.degrees(self.max_speed_rad_s):.4f}deg/s"
                )
        else:
            self.inside_since = None

        if (
            self.command_start_time is not None
            and simulation_time - self.command_start_time
            > ARM_COMMAND_TIMEOUT_S
        ):
            raise RuntimeError(
                "Arm command timed out: "
                f"name={self.last_command_name}, "
                f"max_error={math.degrees(self.max_error_rad):.3f}deg, "
                f"max_speed={math.degrees(self.max_speed_rad_s):.3f}deg/s"
            )

    def stop_and_hold(
        self,
        simulation_time: float,
        reason: str = "",
    ) -> None:
        """
        Hold the six measured joint positions on failure or stop.

        Normal phase transitions retain the last commanded targets.
        """

        for joint_name in ARM_JOINT_TO_ACTUATOR:
            qpos = float(
                self.data.qpos[
                    self.qpos_addresses[joint_name]
                ]
            )
            self.target_rad[joint_name] = qpos

        self.active = False
        self.settled = True
        self.inside_since = None
        self.command_start_time = None
        self.last_command_name = "safe_hold"
        self.max_error_rad = 0.0
        self.max_speed_rad_s = 0.0
        self.update()

        suffix = f" | reason={reason}" if reason else ""
        print(
            "Arm hold: "
            f"t={simulation_time:.3f}s | "
            "Current joint positions are the new actuator targets."
            + suffix
        )

    def summary(self) -> str:
        q_deg = []
        target_deg = []

        for joint_name in ARM_JOINT_TO_ACTUATOR:
            q = float(
                self.data.qpos[
                    self.qpos_addresses[joint_name]
                ]
            )
            q_deg.append(math.degrees(q))
            target_deg.append(
                math.degrees(self.target_rad[joint_name])
            )

        state = (
            "moving"
            if self.active
            else "settled"
            if self.settled
            else "holding"
        )

        q_text = ",".join(f"{value:.1f}" for value in q_deg)
        target_text = ",".join(
            f"{value:.1f}" for value in target_deg
        )

        return (
            f"state={state:7s} "
            f"q_deg=[{q_text}] "
            f"target_deg=[{target_text}] "
            f"max_err={math.degrees(self.max_error_rad):.3f}deg"
        )


def build_initial_joint_angles(
    model: mujoco.MjModel,
    hand_commands: Mapping[str, HandMotionCommand],
) -> dict[str, float]:
    """Construct consistent initial positions for the arm and hand."""

    initial_joint_angles: dict[str, float] = {}
    arm_initial_deg = ARM_INITIAL_DEG
    numeric_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_NUMERIC,
        ARM_INITIAL_NUMERIC_NAME,
    )
    if numeric_id >= 0:
        numeric_size = int(model.numeric_size[numeric_id])
        numeric_address = int(model.numeric_adr[numeric_id])
        numeric_values = np.asarray(
            model.numeric_data[
                numeric_address : numeric_address + numeric_size
            ],
            dtype=np.float64,
        )
        if (
            numeric_size != len(ARM_JOINT_TO_ACTUATOR)
            or not np.all(np.isfinite(numeric_values))
        ):
            raise ValueError(
                f"MJCF numeric {ARM_INITIAL_NUMERIC_NAME!r} must contain "
                f"{len(ARM_JOINT_TO_ACTUATOR)} finite angles in degrees"
            )
        arm_initial_deg = dict(
            zip(ARM_JOINT_TO_ACTUATOR, numeric_values, strict=True)
        )

    # Convert arm angles to radians and check joint limits.
    for joint_name, initial_deg in arm_initial_deg.items():
        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_name,
        )
        if joint_id == -1:
            raise RuntimeError(
                f"Arm joint not found: {joint_name}"
            )

        initial_rad = math.radians(float(initial_deg))
        q_min = float(model.jnt_range[joint_id, 0])
        q_max = float(model.jnt_range[joint_id, 1])

        if not q_min <= initial_rad <= q_max:
            raise ValueError(
                f"{joint_name}: initial angle {initial_deg} deg "
                "exceeds the joint range"
            )

        initial_joint_angles[joint_name] = initial_rad

    # Active RH56 joints.
    initial_active_q: dict[str, float] = {}

    for actuator_name, spec in ACTUATOR_SPECS.items():
        q_min, q_max = get_actuator_q_limits(
            model,
            actuator_name,
        )

        command = hand_commands.get(actuator_name)
        raw = (
            spec.raw_min
            if command is None
            or command.initial_raw is None
            else require_integer(
                command.initial_raw,
                f"{actuator_name}.initial_raw",
            )
        )

        if not spec.raw_min <= raw <= spec.raw_max:
            raise ValueError(
                f"{actuator_name}.initial_raw={raw} "
                f"outside [{spec.raw_min}, {spec.raw_max}]"
            )

        ratio = (
            (raw - spec.raw_min)
            / (spec.raw_max - spec.raw_min)
        )
        initial_q = q_min + ratio * (q_max - q_min)

        initial_active_q[actuator_name] = initial_q
        initial_joint_angles[spec.joint_name] = initial_q

    # Coupled finger joints.
    for actuator_name, second_joint_name in (
        (
            "RH56_index_flex",
            "RH56_right_index_2_joint",
        ),
        (
            "RH56_middle_flex",
            "RH56_right_middle_2_joint",
        ),
        (
            "RH56_ring_flex",
            "RH56_right_ring_2_joint",
        ),
        (
            "RH56_little_flex",
            "RH56_right_little_2_joint",
        ),
    ):
        initial_joint_angles[second_joint_name] = (
            FOUR_FINGER_MIMIC_RATIO
            * initial_active_q[actuator_name]
        )

    # Coupled thumb joints.
    thumb_2_q = initial_active_q["RH56_thumb_flex"]
    thumb_3_q = THUMB_3_TO_2_RATIO * thumb_2_q
    thumb_4_q = THUMB_4_TO_3_RATIO * thumb_3_q

    initial_joint_angles[
        "RH56_right_thumb_3_joint"
    ] = thumb_3_q
    initial_joint_angles[
        "RH56_right_thumb_4_joint"
    ] = thumb_4_q

    return initial_joint_angles


