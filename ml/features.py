#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Feature extraction for robot state regression.

Feature design:
- Normalized joint coordinates of both arms (28 features: 14 per arm)
- Link lengths between consecutive joints (12 features)
- Enhanced features: angles, relative positions, segment orientations

Total: 40 base features or 526 enhanced features.
"""

from typing import Dict, List, Optional, Tuple
import math
import numpy as np


DEFAULT_IMAGE_WIDTH = 1280
DEFAULT_IMAGE_HEIGHT = 720


def _ensure_len7(joints: List[Optional[List[Optional[float]]]]) -> List[Tuple[Optional[float], Optional[float]]]:
    """Ensure exactly 7 joint points with missing points as (None, None)."""
    normalized: List[Tuple[Optional[float], Optional[float]]] = []
    for i in range(7):
        if (i < len(joints) and joints[i] is not None and 
            isinstance(joints[i], (list, tuple)) and len(joints[i]) == 2):
            normalized.append((joints[i][0], joints[i][1]))
        else:
            normalized.append((None, None))
    return normalized


def _normalize_coord(value: Optional[float], scale: float) -> float:
    """Normalize coordinate by image dimension. None -> np.nan"""
    if value is None:
        return float("nan")
    return float(value) / float(scale)


def _pair_distance(p1: Tuple[Optional[float], Optional[float]],
                   p2: Tuple[Optional[float], Optional[float]],
                   img_w: int, img_h: int) -> float:
    """Euclidean distance between two points in normalized coordinates."""
    x1, y1 = p1
    x2, y2 = p2
    if x1 is None or y1 is None or x2 is None or y2 is None:
        return float("nan")
    nx1, ny1 = _normalize_coord(x1, img_w), _normalize_coord(y1, img_h)
    nx2, ny2 = _normalize_coord(x2, img_w), _normalize_coord(y2, img_h)
    return math.hypot(nx2 - nx1, ny2 - ny1)


def make_features_from_skeleton(
    skeleton_pixels: Dict[str, List[List[Optional[float]]]],
    image_size: Tuple[int, int] = (DEFAULT_IMAGE_WIDTH, DEFAULT_IMAGE_HEIGHT)
) -> np.ndarray:
    """
    Build feature vector from skeleton_pixels.
    
    Args:
        skeleton_pixels: {"r1_skeleton_pixels": [[x,y],...], "r2_skeleton_pixels": [[x,y],...]}
        image_size: Image dimensions for normalization
        
    Returns:
        Feature vector of shape (40,) - 28 coordinates + 12 link lengths
    """
    img_w, img_h = image_size
    
    r1_raw = skeleton_pixels.get("r1_skeleton_pixels", [])
    r2_raw = skeleton_pixels.get("r2_skeleton_pixels", [])
    
    r1 = _ensure_len7(r1_raw)
    r2 = _ensure_len7(r2_raw)
    
    coords_norm: List[float] = []
    for (x, y) in r1 + r2:
        coords_norm.append(_normalize_coord(x, img_w))
        coords_norm.append(_normalize_coord(y, img_h))
    
    connections = [(0,1), (1,2), (2,3), (3,4), (4,5), (5,6)]
    lengths: List[float] = []
    for a, b in connections:
        lengths.append(_pair_distance(r1[a], r1[b], img_w, img_h))
    for a, b in connections:
        lengths.append(_pair_distance(r2[a], r2[b], img_w, img_h))
    
    return np.array(coords_norm + lengths, dtype=float)


def vector28_to_skeleton_dict(vector28: List[Optional[float]]) -> Dict[str, List[List[Optional[float]]]]:
    """Convert 28-element vector to skeleton_pixels dictionary."""
    if len(vector28) != 28:
        raise ValueError("Expected vector of length 28")

    def to_pairs(values: List[Optional[float]]) -> List[List[Optional[float]]]:
        return [[values[i], values[i+1]] for i in range(0, len(values), 2)]

    return {
        "r1_skeleton_pixels": to_pairs(list(vector28[:14])),
        "r2_skeleton_pixels": to_pairs(list(vector28[14:])),
    }


# ===========================================================================
# G1 humanoid feature extraction (ported from bakup/robot_pipeline.py)
# ===========================================================================

# Joint order for G1 feature extraction (10 named links -> 20 coord features).
G1_JOINT_NAMES = [
    "left_wrist_pitch_link", "left_wrist_yaw_link", "left_gripper_root",
    "left_finger1", "left_finger2",
    "right_wrist_pitch_link", "right_wrist_yaw_link", "right_gripper_root",
    "right_finger1", "right_finger2",
]


def _g1_normalize(coord: Optional[float], dimension: float) -> float:
    if coord is None:
        return float("nan")
    return float(coord) / float(dimension)


def _g1_pair_distance(p1: List[float], p2: List[float]) -> float:
    if any(np.isnan([p1[0], p1[1], p2[0], p2[1]])):
        return float("nan")
    return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))


def make_features_from_skeleton_g1(
    skeleton_pixels: Dict[str, List[Optional[float]]],
    image_size: Tuple[int, int] = (DEFAULT_IMAGE_WIDTH, DEFAULT_IMAGE_HEIGHT),
) -> np.ndarray:
    """
    Convert a G1 named-joint skeleton dictionary into a 24-dim feature vector.

    G1 skeleton_pixels is a flat dict of named links:
        {"left_wrist_pitch_link": [x, y], "left_gripper_root": [x, y], ...}

    Returns:
        Feature vector of shape (24,) = 20 normalized coordinates + 4 link distances.
    """
    image_width, image_height = image_size

    # 20 coordinate features (10 joints x 2)
    coords: List[float] = []
    for joint_name in G1_JOINT_NAMES:
        joint = skeleton_pixels.get(joint_name)
        if joint is not None and len(joint) >= 2:
            coords.append(_g1_normalize(joint[0], image_width))
            coords.append(_g1_normalize(joint[1], image_height))
        else:
            coords.extend([float("nan"), float("nan")])

    # 4 link distances: 2 per arm along the wrist->gripper chain.
    distances: List[float] = []
    for chain in (
        ["left_wrist_pitch_link", "left_wrist_yaw_link", "left_gripper_root"],
        ["right_wrist_pitch_link", "right_wrist_yaw_link", "right_gripper_root"],
    ):
        for i in range(len(chain) - 1):
            j1 = skeleton_pixels.get(chain[i])
            j2 = skeleton_pixels.get(chain[i + 1])
            if j1 is not None and j2 is not None and len(j1) >= 2 and len(j2) >= 2:
                p1 = [_g1_normalize(j1[0], image_width), _g1_normalize(j1[1], image_height)]
                p2 = [_g1_normalize(j2[0], image_width), _g1_normalize(j2[1], image_height)]
                distances.append(_g1_pair_distance(p1, p2))
            else:
                distances.append(float("nan"))

    return np.array(coords + distances, dtype=np.float32)


# ===========================================================================
# Enhanced UR3 feature extraction (ported from ICRA2025)
# ===========================================================================

def make_enhanced_features_from_skeleton(
    skeleton_pixels: Dict[str, List[List[Optional[float]]]],
    enhanced_features: Dict[str, float],
    image_size: Tuple[int, int] = (DEFAULT_IMAGE_WIDTH, DEFAULT_IMAGE_HEIGHT),
) -> np.ndarray:
    """
    Build the enhanced (526-dim) feature vector for UR3.

    Combines the 28 normalized coordinates with the precomputed enhanced
    features (link lengths, joint angles, relative positions, orientations),
    ordered deterministically by feature-type then key name.
    """
    img_w, img_h = image_size

    r1 = _ensure_len7(skeleton_pixels.get("r1_skeleton_pixels", []))
    r2 = _ensure_len7(skeleton_pixels.get("r2_skeleton_pixels", []))

    coords_norm: List[float] = []
    for (x, y) in r1 + r2:
        coords_norm.append(_normalize_coord(x, img_w))
        coords_norm.append(_normalize_coord(y, img_h))

    link_features = {k: v for k, v in enhanced_features.items() if "link_" in k}
    angle_features = {k: v for k, v in enhanced_features.items() if "angle_" in k}
    rel_pos_features = {k: v for k, v in enhanced_features.items() if "rel_pos_" in k}
    orientation_features = {k: v for k, v in enhanced_features.items() if "segment_" in k}

    enhanced_list: List[float] = []
    for feature_dict in (link_features, angle_features, rel_pos_features, orientation_features):
        for key in sorted(feature_dict.keys()):
            enhanced_list.append(feature_dict[key])

    return np.array(coords_norm + enhanced_list, dtype=float)


def make_features_from_enhanced_frame(
    frame_data: Dict,
    image_size: Tuple[int, int] = (DEFAULT_IMAGE_WIDTH, DEFAULT_IMAGE_HEIGHT),
) -> np.ndarray:
    """Extract the enhanced feature vector from a single enhanced-episode frame."""
    return make_enhanced_features_from_skeleton(
        frame_data["skeleton_pixels"], frame_data["enhanced_features"], image_size
    )