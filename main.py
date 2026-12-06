from ultralytics import YOLO
import cv2

model = YOLO("yolo26n.pt")

def main():
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame) # model.predict(source=frame) and model(frame) are the same
        annotated_frame = results[0].plot(conf=True, boxes=False)
        cv2.imshow("yolo + openCv", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import cv2
    import numpy as np
    from ultralytics import YOLO

    model = YOLO("yolo26n-seg.pt")
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = model.predict(source=frame)

        img = results[0].orig_img.copy()
        binary_mask = np.zeros(img.shape[:2], dtype=np.uint8)

        if results[0].masks is not None:
            contour = results[0].masks.xy[0].astype(np.int32).reshape(-1, 1, 2)
            cv2.drawContours(binary_mask, [contour], -1, 255, thickness=cv2.FILLED)
        isolated = cv2.bitwise_and(img, img, mask=binary_mask)
        cv2.imshow("yolo + openCv", isolated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

