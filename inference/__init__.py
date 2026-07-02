"""Inference module for Video-to-Manipulation pipeline."""

from inference.video_utils import extract_frames
from inference.pipeline import ManipulationPipeline

__all__ = ["extract_frames", "ManipulationPipeline", "YoloPoseDetector"]


def __getattr__(name):
    # Lazy import so `import inference` works without ultralytics installed.
    if name == "YoloPoseDetector":
        from inference.yolo_detector import YoloPoseDetector
        return YoloPoseDetector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
