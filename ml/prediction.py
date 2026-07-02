#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prediction API for robot state regression.

Routes feature extraction by robot type ("ur3" or "g1") and loads the model
through ModelManager, which handles both the plain-Pipeline and dict artifact
formats transparently.
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from ml.robot_profiles import get_profile
from ml.model import ModelManager
from ml.features import (
    make_features_from_skeleton,
    make_features_from_skeleton_g1,
    make_enhanced_features_from_skeleton,
    vector28_to_skeleton_dict,
)

# Dispatch table: robot feature_fn name -> callable.
_FEATURE_FNS = {
    "make_features_from_skeleton": make_features_from_skeleton,
    "make_features_from_skeleton_g1": make_features_from_skeleton_g1,
}


def extract_features(
    skeleton_pixels: Union[Dict, List],
    robot_type: str = "ur3",
    image_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Build the base feature vector for ``robot_type`` from skeleton pixels."""
    profile = get_profile(robot_type)
    size = image_size or profile.image_size
    fn = _FEATURE_FNS[profile.feature_fn]
    return fn(skeleton_pixels, image_size=size)


def predict_state(
    skeleton_pixels: Union[Dict, List],
    model_path: str,
    robot_type: str = "ur3",
    image_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Predict a robot joint-state vector from skeleton pixels.

    Args:
        skeleton_pixels: UR3 dict {"r1_skeleton_pixels": ..., "r2_skeleton_pixels": ...}
                         or G1 named-joint dict {"left_wrist_pitch_link": [x, y], ...}.
        model_path: Path to a trained model (.joblib).
        robot_type: "ur3" (14-dim) or "g1" (16-dim).
        image_size: Optional (width, height) override for normalization.

    Returns:
        Predicted state vector (14 or 16 elements).
    """
    features = extract_features(skeleton_pixels, robot_type=robot_type, image_size=image_size)
    manager = ModelManager(model_path, robot_type=robot_type)
    return manager.predict(features)


def predict_state_enhanced(
    skeleton_pixels: Dict[str, List[List[Optional[float]]]],
    enhanced_features: Dict[str, float],
    model_path: str,
    image_size: Tuple[int, int] = (1280, 720),
) -> np.ndarray:
    """
    Predict UR3 state from the enhanced 526-dim feature set.

    Args:
        skeleton_pixels: UR3 skeleton dictionary.
        enhanced_features: Precomputed enhanced features (link/angle/rel_pos/segment).
        model_path: Path to a trained enhanced model (.joblib).
        image_size: Image dimensions for normalization.

    Returns:
        Predicted 14-dim state vector.
    """
    features = make_enhanced_features_from_skeleton(
        skeleton_pixels, enhanced_features, image_size
    )
    manager = ModelManager(model_path, robot_type="ur3")
    return manager.predict(features)
