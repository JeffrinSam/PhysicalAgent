#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO pose detection: image -> skeleton_pixels.

Wraps an ultralytics YOLO pose model and converts its per-arm keypoints into
the ``skeleton_pixels`` structure expected by the ML feature extractors:

  * UR3 ("pixels_list"):
        {"r1_skeleton_pixels": [[x, y], ...], "r2_skeleton_pixels": [[x, y], ...]}
  * G1  ("named_dict"):
        {"left_wrist_pitch_link": [x, y], "left_gripper_root": [x, y], ...}

Left/right arms are matched by looking for "left"/"right" in the detected
class name, so the same detector works regardless of the exact class labels a
given trained model uses. Undetected keypoints ((0, 0)) become ``None`` so the
model's imputer handles them.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union

import numpy as np

from ml.robot_profiles import get_profile, RobotProfile


def _clean_point(x: float, y: float) -> Optional[List[float]]:
    """Return [x, y] for a valid keypoint, or None for an undetected (0,0) one."""
    if x is None or y is None or (x <= 0 and y <= 0):
        return None
    return [float(x), float(y)]


class YoloPoseDetector:
    """Run YOLO pose inference and produce robot-specific skeleton_pixels."""

    def __init__(self, weights: str, robot_type: str = "ur3", device: str = "cuda"):
        """
        Args:
            weights: Path to a trained YOLO pose model (.pt).
            robot_type: "ur3" or "g1" (selects output skeleton format).
            device: "cuda" or "cpu"; falls back to CPU if CUDA is unavailable.
        """
        from ultralytics import YOLO  # imported lazily so ml/ works without it

        self.profile: RobotProfile = get_profile(robot_type)
        self.robot_type = robot_type
        self.device = self._resolve_device(device)
        self.model = YOLO(weights)
        # Precompute left/right named-joint lists for the G1 "named_dict" format.
        self._left_names = [n for n in self.profile.keypoint_names if n.startswith("left")]
        self._right_names = [n for n in self.profile.keypoint_names if n.startswith("right")]

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "cuda":
            try:
                import torch
                if not torch.cuda.is_available():
                    return "cpu"
            except Exception:
                return "cpu"
        return device

    def _empty_skeleton(self) -> Union[Dict, Dict]:
        if self.profile.skeleton_format == "pixels_list":
            return {"r1_skeleton_pixels": [], "r2_skeleton_pixels": []}
        return {name: None for name in self.profile.keypoint_names}

    def detect(self, image_path: str) -> Dict:
        """Run detection on one image and return its skeleton_pixels dict."""
        skeleton = self._empty_skeleton()
        results = self.model(image_path, device=self.device, verbose=False)
        if not results:
            return skeleton
        result = results[0]

        # Number of detections is driven by the boxes; keypoints may report a
        # non-zero length even when there are no detections, so guard on boxes.
        boxes = result.boxes
        n = len(boxes) if boxes is not None else 0
        if n == 0 or result.keypoints is None:
            return skeleton

        names = getattr(self.model, "names", {})
        kp_xy = result.keypoints.xy.cpu().numpy()  # shape (n, K, 2)
        for j in range(min(n, kp_xy.shape[0])):
            class_id = int(boxes.cls[j])
            class_name = str(names.get(class_id, f"class_{class_id}")).lower()
            points = kp_xy[j].tolist()
            self._assign(skeleton, class_name, points)

        return skeleton

    def _assign(self, skeleton: Dict, class_name: str, points: List[List[float]]) -> None:
        is_left = "left" in class_name
        is_right = "right" in class_name

        if self.profile.skeleton_format == "pixels_list":
            cleaned = [
                _clean_point(p[0], p[1]) if len(p) >= 2 else None
                for p in points
            ]
            if is_left:
                skeleton["r1_skeleton_pixels"] = cleaned
            elif is_right:
                skeleton["r2_skeleton_pixels"] = cleaned
        else:  # named_dict (G1)
            target_names = self._left_names if is_left else self._right_names if is_right else []
            for name, p in zip(target_names, points):
                if len(p) >= 2:
                    skeleton[name] = _clean_point(p[0], p[1])
