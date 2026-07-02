#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset loading utilities for the video-to-manipulation training pipeline.

Reads episode datasets in the ``episode_data.json`` format used by both the
UR3 (ICRA2025) and G1 (bakup) projects, extracts the robot-appropriate feature
vectors, and returns stacked ``(X, y)`` arrays ready for regression.

Each ``episode_data.json`` is either:
    {"frames": [ {"skeleton_pixels": ..., "state": [...]}, ... ], ...}
or a bare list of such frame dicts. Both are handled.
"""

from __future__ import annotations

import copy
import glob
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ml.robot_profiles import RobotProfile, get_profile
from ml.features import (
    make_features_from_skeleton,
    make_features_from_skeleton_g1,
)

_FEATURE_FNS = {
    "make_features_from_skeleton": make_features_from_skeleton,
    "make_features_from_skeleton_g1": make_features_from_skeleton_g1,
}


def _iter_frames(obj) -> List[Dict]:
    """Return the list of frame dicts from a loaded episode JSON."""
    if isinstance(obj, dict):
        return obj.get("frames", [])
    if isinstance(obj, list):
        return obj
    return []


def find_episode_files(data_dir: str) -> List[str]:
    """
    Find episode JSON files under ``data_dir``.

    Accepts a directory of ``episode_*/episode_data.json``, a single episode
    directory, or a direct path to a ``.json`` file.
    """
    p = Path(data_dir)
    if p.is_file() and p.suffix == ".json":
        return [str(p)]

    candidates = sorted(glob.glob(os.path.join(data_dir, "episode_*", "episode_data.json")))
    if candidates:
        return candidates

    # data_dir may itself be an episode directory
    direct = os.path.join(data_dir, "episode_data.json")
    if os.path.exists(direct):
        return [direct]

    # fall back to any *.json in the directory
    return sorted(glob.glob(os.path.join(data_dir, "*.json")))


def augment_with_nans(
    skeleton_pixels: Dict,
    profile: RobotProfile,
    n_variants: Tuple[int, int] = (3, 4),
    n_nans: Tuple[int, int] = (1, 6),
) -> List[Dict]:
    """
    Return the original skeleton plus a few NaN-corrupted variants.

    Handles both skeleton formats:
      * "pixels_list" (UR3): {"r1_skeleton_pixels": [[x, y] x7], "r2_...": ...}
      * "named_dict"  (G1): {"left_wrist_pitch_link": [x, y], ...}

    NaNs (represented as None) simulate keypoints YOLO fails to detect, which
    the model's imputer must then handle at inference time.
    """
    results = [skeleton_pixels]
    n_aug = random.randint(*n_variants)

    for _ in range(n_aug):
        aug = copy.deepcopy(skeleton_pixels)
        k = random.randint(*n_nans)

        if profile.skeleton_format == "pixels_list":
            positions = []
            for arm in ("r1_skeleton_pixels", "r2_skeleton_pixels"):
                joints = aug.get(arm, [])
                for j in range(min(len(joints), profile.n_keypoints_per_arm)):
                    for c in range(2):
                        positions.append((arm, j, c))
            for arm, j, c in random.sample(positions, min(k, len(positions))):
                aug[arm][j][c] = None
        else:  # named_dict (G1)
            positions = []
            for name in profile.keypoint_names:
                if name in aug and aug[name] is not None:
                    for c in range(2):
                        positions.append((name, c))
            for name, c in random.sample(positions, min(k, len(positions))):
                aug[name][c] = None

        results.append(aug)

    return results


def load_episodes(
    data_dir: str,
    robot_type: str = "ur3",
    augment: bool = False,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load all episodes under ``data_dir`` into feature/target arrays.

    Args:
        data_dir: Directory of episodes (or a single episode / json file).
        robot_type: "ur3" or "g1".
        augment: If True, add NaN-corrupted variants of each frame.
        seed: RNG seed for reproducible augmentation.

    Returns:
        X: (N, feature_dim) float array.
        y: (N, state_dim) float array.
    """
    random.seed(seed)
    profile = get_profile(robot_type)
    feature_fn = _FEATURE_FNS[profile.feature_fn]

    files = find_episode_files(data_dir)
    if not files:
        raise FileNotFoundError(f"No episode JSON files found under: {data_dir}")

    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    n_original = 0

    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)

        for frame in _iter_frames(data):
            skeleton = frame.get("skeleton_pixels")
            state = np.asarray(frame.get("state", []), dtype=float)
            if skeleton is None or state.shape[0] != profile.state_dim:
                continue

            n_original += 1
            skeletons = (
                augment_with_nans(skeleton, profile) if augment else [skeleton]
            )
            for sk in skeletons:
                X_list.append(feature_fn(sk, image_size=profile.image_size))
                y_list.append(state)

    if not X_list:
        raise ValueError(
            f"No usable frames (state_dim={profile.state_dim}) found under {data_dir}"
        )

    X = np.vstack(X_list).astype(float)
    y = np.vstack(y_list).astype(float)
    print(
        f"Loaded {n_original} frames from {len(files)} episode file(s) "
        f"-> {X.shape[0]} samples (augment={augment}), "
        f"X{X.shape}, y{y.shape}"
    )
    return X, y
