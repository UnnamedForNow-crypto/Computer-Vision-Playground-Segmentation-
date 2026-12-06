"""Explore YOLO instance segmentation and object tracking."""

import cv2
from ultralytics import YOLO


def main():
    model = YOLO("models/yolo26n-seg.pt")
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            verbose=False
        )

        annotated = results[0].plot(
            boxes=True,
            masks=True,
            labels=True,
            conf=True
        )

        cv2.imshow("YOLO - Instance Segmentation", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
