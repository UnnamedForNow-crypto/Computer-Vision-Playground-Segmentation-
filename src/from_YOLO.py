"""Explore class-based instance segmentation with YOLO and OpenCV."""

from pathlib import Path

from ultralytics import YOLO

from reveal import run_reveal, ultralytics_masks


def main():
    checkpoint = Path("models/yolo26n-seg.pt")
    model = YOLO(str(checkpoint) if checkpoint.exists() else checkpoint.name)

    def segment(frame):
        result = model.predict(frame, retina_masks=True, verbose=False)[0]
        return ultralytics_masks(result, frame.shape[:2])

    run_reveal(segment, "YOLO")


if __name__ == "__main__":
    main()
