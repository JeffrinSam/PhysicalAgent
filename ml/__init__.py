"""Machine learning module for Video-to-Manipulation pipeline."""

from ml.robot_profiles import RobotProfile, get_profile, available_robots
from ml.features import (
    make_features_from_skeleton,
    make_features_from_skeleton_g1,
    make_enhanced_features_from_skeleton,
    make_features_from_enhanced_frame,
    vector28_to_skeleton_dict,
)
from ml.prediction import predict_state, predict_state_enhanced, extract_features
from ml.model import create_pipeline, ModelManager, denormalize_state

__all__ = [
    "RobotProfile",
    "get_profile",
    "available_robots",
    "make_features_from_skeleton",
    "make_features_from_skeleton_g1",
    "make_enhanced_features_from_skeleton",
    "make_features_from_enhanced_frame",
    "vector28_to_skeleton_dict",
    "predict_state",
    "predict_state_enhanced",
    "extract_features",
    "create_pipeline",
    "ModelManager",
    "denormalize_state",
]
