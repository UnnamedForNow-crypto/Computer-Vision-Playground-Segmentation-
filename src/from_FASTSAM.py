"""Explore class-agnostic segmentation using FastSAM."""

import cv2
from ultralytics import FastSAM


def main():
    model = FastSAM("models/FastSAM-s.pt")
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(
            source=frame,
            retina_masks=True,
            conf=0.4,
            iou=0.9,
            verbose=False
        )

        annotated = results[0].plot(
            boxes=False,
            masks=True,
            labels=False,
            conf=False
        )

        cv2.imshow("FastSAM - Everything Mode", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
