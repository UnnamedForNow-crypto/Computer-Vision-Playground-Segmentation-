"""Explore prompt-free automatic mask generation with SAM 2.1."""

from pathlib import Path

from ultralytics import SAM

from reveal import run_reveal, ultralytics_masks


def main():
    checkpoint = Path("models/sam2.1_t.pt")
    model = SAM(str(checkpoint) if checkpoint.exists() else checkpoint.name)

    def segment(frame):
        result = model.predict(frame, verbose=False)[0]
        return ultralytics_masks(result, frame.shape[:2])

    run_reveal(segment, "SAM 2.1")


if __name__ == "__main__":
    main()
