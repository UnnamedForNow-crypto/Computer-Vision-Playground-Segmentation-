"""Explore fast, class-agnostic segmentation with FastSAM and OpenCV."""

from pathlib import Path

from ultralytics import FastSAM

from reveal import run_reveal, ultralytics_masks


def main():
    checkpoint = Path("models/FastSAM-s.pt")
    model = FastSAM(str(checkpoint) if checkpoint.exists() else checkpoint.name)

    def segment(frame):
        result = model.predict(frame, retina_masks=True, verbose=False)[0]
        return ultralytics_masks(result, frame.shape[:2])

    run_reveal(segment, "FastSAM")


if __name__ == "__main__":
    main()
