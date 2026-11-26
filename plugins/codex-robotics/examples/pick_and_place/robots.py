"""Robot configuration and MuJoCo joint mapping for the shared grasp demo."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Robot:
    name: str
    arm_joints: tuple[str, ...]
    arm_actuators: tuple[str, ...]
    finger_joints: tuple[str, ...]
    gripper_actuator: str
    first_moving_link: str
    fingertips: tuple[str, ...]
    home: tuple[float, ...]
    park: tuple[float, ...]
    open_positions: tuple[float, ...]
    open_control: float
    closed_control: float
    hover_z: float
    grasp_z: float
    place_z: float
    grasp_offset: tuple[float, float, float]
    site_offset_m: float


_SO101_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
_PANDA_HOME = (0, -.4, 0, -2.1, 0, 1.7, .7854)

ROBOTS = {
    "so101": Robot(
        name="SO-101",
        arm_joints=_SO101_JOINTS,
        arm_actuators=_SO101_JOINTS,
        finger_joints=("gripper",),
        gripper_actuator="gripper",
        first_moving_link="shoulder",
        fingertips=("gripper", "moving_jaw_so101_v1"),
        home=(0, -.6, .5, .7, 0),
        park=(1.25, -.6, .5, .7, 0),
        open_positions=(.45,),
        open_control=.45,
        closed_control=-.07,
        hover_z=.066,
        grasp_z=.027,
        place_z=.043,
        grasp_offset=(0, .002, 0),
        site_offset_m=.001,
    ),
    "panda": Robot(
        name="Franka Panda",
        arm_joints=tuple(f"joint{i}" for i in range(1, 8)),
        arm_actuators=tuple(f"actuator{i}" for i in range(1, 8)),
        finger_joints=("finger_joint1", "finger_joint2"),
        gripper_actuator="actuator8",
        first_moving_link="link1",
        fingertips=("left_finger", "right_finger"),
        home=_PANDA_HOME,
        park=(1.25, *_PANDA_HOME[1:]),
        open_positions=(.04, .04),
        open_control=255,
        closed_control=0,
        hover_z=.09,
        grasp_z=.016,
        place_z=.041,
        grasp_offset=(0, 0, 0),
        site_offset_m=0,
    ),
}


class RobotJoints:
    def __init__(self, model, robot):
        ids = [model.joint(name).id for name in robot.arm_joints]
        fingers = [model.joint(name).id for name in robot.finger_joints]
        self.arm_qpos = model.jnt_qposadr[ids]
        self.arm_dofs = model.jnt_dofadr[ids]
        self.arm_ctrl = [model.actuator(name).id for name in robot.arm_actuators]
        self.gripper_ctrl = model.actuator(robot.gripper_actuator).id
        self.finger_qpos = model.jnt_qposadr[fingers]
        self.qpos = np.concatenate((self.arm_qpos, self.finger_qpos))
        self.arm_bounds = model.jnt_range[ids]
        self.bounds = model.jnt_range[ids + fingers]
        self.count = len(ids)

    def command(self, data, arm, grip):
        data.ctrl[self.arm_ctrl] = arm
        data.ctrl[self.gripper_ctrl] = grip

    def initialize(self, data, arm, robot):
        data.qpos[self.arm_qpos] = arm
        data.qpos[self.finger_qpos] = robot.open_positions
        self.command(data, arm, robot.open_control)
