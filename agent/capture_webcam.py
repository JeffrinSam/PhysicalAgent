"""Interactive webcam capture tool for saving scene photos to feed the agent."""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2

DEFAULT_OUTPUT_DIR = Path("media/input")


def find_camera(max_index: int = 10) -> int:
    """Return the first accessible camera index within the given range."""
    for index in range(max_index + 1):
        camera = cv2.VideoCapture(index)
        if camera.isOpened():
            camera.release()
            return index
        camera.release()
    raise RuntimeError("No accessible webcam found. Try plugging one in or increasing max_index.")


def save_frame(frame, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = output_dir / f"webcam_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    if not cv2.imwrite(str(filename), frame):
        raise RuntimeError(f"Failed to write image to {filename}.")
    return filename


def capture_loop(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    camera_index: Optional[int] = None,
    max_index: int = 15,
) -> None:
    if camera_index is None:
        camera_index = find_camera(max_index=max_index)

    def open_camera(index: int) -> cv2.VideoCapture:
        cam = cv2.VideoCapture(index)
        if not cam.isOpened():
            cam.release()
            raise RuntimeError(f"Unable to access webcam at index {index}.")
        return cam

    camera = open_camera(camera_index)
    print("Press 'p' to take a photo, 'n' for next camera, 'q' to quit.")
    latest_save: Optional[Path] = None

    while True:
        success, frame = camera.read()
        if not success:
            print("Failed to read from webcam. Exiting.")
            break

        if latest_save is not None:
            cv2.putText(frame, f"Last saved: {latest_save.name}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Webcam", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("p"):
            latest_save = save_frame(frame, output_dir)
            print(f"Saved photo to {latest_save}")
        elif key == ord("n"):
            camera_index += 1
            if camera_index > max_index:
                print("Reached max camera index, wrapping to 0.")
                camera_index = 0
            try:
                new_camera = open_camera(camera_index)
            except RuntimeError as exc:
                print(exc)
                print("Staying on current camera.")
            else:
                camera.release()
                camera = new_camera
                latest_save = None
                print(f"Switched to camera index {camera_index}.")
        elif key == ord("q"):
            print("Quitting.")
            break

    camera.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture webcam photos for the video agent")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Directory to save photos (default: media/input)")
    args = parser.parse_args()
    capture_loop(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
