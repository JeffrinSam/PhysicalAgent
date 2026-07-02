#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robot profiles: a single source of truth for the differences between the
supported robots so the rest of the pipeline can stay robot-agnostic.

Two robots are supported:

- "ur3": bimanual UR3 arms.
    * skeleton_pixels format = "pixels_list"
        {"r1_skeleton_pixels": [[x, y] x7], "r2_skeleton_pixels": [[x, y] x7]}
    * 40 base features (28 normalized coords + 12 link lengths)
    * 14-dim joint state.

- "g1": Unitree G1 humanoid upper body.
    * skeleton_pixels format = "named_dict"
        {"left_wrist_pitch_link": [x, y], "left_wrist_yaw_link": [x, y], ...}
    * 24 features (20 normalized coords + 4 link distances)
    * 16-dim joint state (14 arm joints + 2 grippers).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass(frozen=True)
class RobotProfile:
    """Static description of a robot's skeleton and joint-state layout."""

    name: str
    state_dim: int
    skeleton_format: str          # "pixels_list" (UR3) or "named_dict" (G1)
    feature_fn: str               # key into ml.features dispatch
    feature_dim: int              # length of the base feature vector
    joint_names: List[str]        # names of the predicted state dimensions
    keypoint_names: List[str] = field(default_factory=list)  # G1 named joints
    n_keypoints_per_arm: int = 7  # UR3 arms have 7 keypoints each
    image_size: Tuple[int, int] = (1280, 720)


# ---------------------------------------------------------------------------
# UR3 bimanual arms (ICRA2025 lineage)
# ---------------------------------------------------------------------------
_UR3 = RobotProfile(
    name="ur3",
    state_dim=14,
    skeleton_format="pixels_list",
    feature_fn="make_features_from_skeleton",
    feature_dim=40,
    n_keypoints_per_arm=7,
    joint_names=[
        "left_shoulder_pan", "left_shoulder_lift", "left_elbow",
        "left_wrist_1", "left_wrist_2", "left_wrist_3", "left_finger",
        "right_shoulder_pan", "right_shoulder_lift", "right_elbow",
        "right_wrist_1", "right_wrist_2", "right_wrist_3", "right_finger",
    ],
)


# ---------------------------------------------------------------------------
# G1 humanoid (bakup/robot_pipeline.py lineage)
# ---------------------------------------------------------------------------
# Keypoint order must match make_features_from_skeleton_g1 (10 named links).
_G1_KEYPOINTS = [
    "left_wrist_pitch_link", "left_wrist_yaw_link", "left_gripper_root",
    "left_finger1", "left_finger2",
    "right_wrist_pitch_link", "right_wrist_yaw_link", "right_gripper_root",
    "right_finger1", "right_finger2",
]

_G1 = RobotProfile(
    name="g1",
    state_dim=16,
    skeleton_format="named_dict",
    feature_fn="make_features_from_skeleton_g1",
    feature_dim=24,
    keypoint_names=_G1_KEYPOINTS,
    n_keypoints_per_arm=5,
    joint_names=[
        "LeftShoulderPitch", "LeftShoulderRoll", "LeftShoulderYaw", "LeftElbow",
        "LeftWristRoll", "LeftWristPitch", "LeftWristYaw",
        "RightShoulderPitch", "RightShoulderRoll", "RightShoulderYaw", "RightElbow",
        "RightWristRoll", "RightWristPitch", "RightWristYaw",
        "LeftGripper", "RightGripper",
    ],
)


_PROFILES = {
    "ur3": _UR3,
    "g1": _G1,
}


def get_profile(robot_type: str) -> RobotProfile:
    """Return the RobotProfile for ``robot_type`` ("ur3" or "g1")."""
    key = (robot_type or "").strip().lower()
    if key not in _PROFILES:
        raise ValueError(
            f"Unknown robot_type {robot_type!r}. Supported: {sorted(_PROFILES)}"
        )
    return _PROFILES[key]


def available_robots() -> List[str]:
    """List supported robot type keys."""
    return sorted(_PROFILES)
