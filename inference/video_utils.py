#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video processing utilities: extract frames from a video at a target FPS.

A 5-second clip at fps=3 yields ~15 frames. Frames are written as
zero-padded JPEGs (``frame_000000.jpg`` ...) to keep ordering stable and to
match the dataset naming convention used elsewhere in the project.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

import cv2


def extract_frames(video_path: str, out_dir: str, fps: int = 3) -> List[str]:
    """
    Extract frames from ``video_path`` at ``fps`` frames per second.

    Args:
        video_path: Path to the input video file.
        out_dir: Directory to write extracted frames into (created if needed).
        fps: Target sampling rate in frames per second.

    Returns:
        Ordered list of written frame file paths.

    Raises:
        FileNotFoundError: if the video cannot be opened.
    """
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(round(video_fps / fps))) if video_fps > 0 else 1

    print(
        f"Video: {total_frames} frames @ {video_fps:.2f} FPS; "
        f"sampling every {frame_interval} frame(s) -> target {fps} FPS"
    )

    saved: List[str] = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            out_path = os.path.join(out_dir, f"frame_{len(saved):06d}.jpg")
            cv2.imwrite(out_path, frame)
            saved.append(out_path)
        frame_count += 1

    cap.release()
    print(f"Extracted {len(saved)} frames to {out_dir}")
    return saved
