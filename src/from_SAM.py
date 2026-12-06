"""Explore automatic mask generation using SAM 2.1."""

import cv2
from ultralytics import SAM


def main():
    model = SAM("models/sam2.1_t.pt")
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(
            source=frame,
            verbose=False
        )

        annotated = results[0].plot(
            boxes=False,
            masks=True,
            labels=False,
            conf=False
        )

        cv2.imshow("SAM 2.1 - Everything Mode", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
