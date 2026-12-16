"""AgileX Piper: kept for backward compatibility; the robot is defined in configs/piper.yaml."""

import numpy as np

from scrubbench.embodiments import spec as _spec
from scrubbench.embodiments.kinematics import SerialChain

SPEC = _spec.load("piper")
HOME = SPEC.home
ASSET = SPEC.asset_path()
ARM_DOFS = SPEC.arm_joints
FINGER_DOFS = SPEC.gripper_joints
FINGER_STROKE = float(abs(SPEC.gripper["open"][0]))


def PiperKinematics(tcp_offset=0.12):
    k = SPEC.arm["kinematics"]
    return SerialChain.from_urdf(SPEC.urdf_path(), k["base_link"], k["tip_link"], tcp=[0.0, 0.0, tcp_offset])


def finger_targets(opening):
    return SPEC.finger_targets(opening)
