#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
End-to-end inference pipeline: video -> joint positions.

Flow:
    5-second video
      -> extract_frames (video_utils)
      -> YOLO pose detection per frame (yolo_detector)
      -> feature extraction (ml.prediction.extract_features)
      -> ML regressor (ml.model.ModelManager)
      -> per-frame joint-position predictions

Example:
    from inference.pipeline import ManipulationPipeline

    pipe = ManipulationPipeline(
        model_path="models/ur3.joblib",
        yolo_weights="models/yolo_pose.pt",
        robot_type="ur3",
    )
    result = pipe.process_video("clip.mp4")
    print(result["joint_positions"].shape)   # (num_frames, state_dim)
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ml.robot_profiles import get_profile
from ml.model import ModelManager
from ml.prediction import extract_features
from inference.video_utils import extract_frames
from inference.yolo_detector import YoloPoseDetector


class ManipulationPipeline:
    """Turn a video into predicted robot joint positions."""

    def __init__(
        self,
        model_path: str,
        yolo_weights: str,
        robot_type: str = "ur3",
        fps: int = 3,
        device: str = "cuda",
    ):
        self.profile = get_profile(robot_type)
        self.robot_type = robot_type
        self.fps = fps
        self.model = ModelManager(model_path, robot_type=robot_type)
        self.detector = YoloPoseDetector(yolo_weights, robot_type=robot_type, device=device)

    def predict_frame(self, image_path: str) -> np.ndarray:
        """Predict the joint-state vector for a single image."""
        skeleton = self.detector.detect(image_path)
        features = extract_features(skeleton, robot_type=self.robot_type,
                                    image_size=self.profile.image_size)
        return self.model.predict(features)

    def process_frames(self, frame_paths: List[str]) -> Dict:
        """Run detection + prediction over an ordered list of frame images."""
        predictions: List[np.ndarray] = []
        for fp in frame_paths:
            predictions.append(self.predict_frame(fp))
        joint_positions = (
            np.vstack(predictions) if predictions
            else np.empty((0, self.profile.state_dim))
        )
        return {
            "joint_positions": joint_positions,
            "joint_names": self.profile.joint_names,
            "frames": frame_paths,
            "robot_type": self.robot_type,
        }

    def process_video(self, video_path: str, out_dir: Optional[str] = None) -> Dict:
        """
        Extract frames from ``video_path`` and predict joint positions per frame.

        Args:
            video_path: Path to the input video.
            out_dir: Where to write extracted frames (a temp dir if omitted).

        Returns:
            {"joint_positions": ndarray[T, state_dim], "joint_names": [...],
             "frames": [...], "robot_type": str}
        """
        tmp: Optional[tempfile.TemporaryDirectory] = None
        if out_dir is None:
            tmp = tempfile.TemporaryDirectory(prefix="v2m_frames_")
            out_dir = tmp.name
        try:
            frame_paths = extract_frames(video_path, out_dir, fps=self.fps)
            result = self.process_frames(frame_paths)
        finally:
            if tmp is not None:
                tmp.cleanup()
        return result
