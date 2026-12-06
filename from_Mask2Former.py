import cv2
import numpy as np
import torch
import time
import threading

from transformers import AutoImageProcessor
from transformers import Mask2FormerForUniversalSegmentation

name = "facebook/mask2former-swin-tiny-coco-panoptic"

device = "cuda" if torch.cuda.is_available() else "cpu"

processor = AutoImageProcessor.from_pretrained(name)
model = Mask2FormerForUniversalSegmentation.from_pretrained(name)

model.to(device)
model.eval()

latest_frame = None
latest_result = None
running = True

lock = threading.Lock()


def segment_frame(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    inputs = processor(images=rgb, return_tensors="pt")
    inputs = inputs.to(device)

    with torch.inference_mode():
        outputs = model(**inputs)

    result = processor.post_process_panoptic_segmentation(
        outputs,
        target_sizes=[frame.shape[:2]]
    )[0]

    segmentation = result["segmentation"].cpu().numpy()

    elements = []

    for segment in result["segments_info"]:
        mask = segmentation == segment["id"]
        area = np.sum(mask)

        elements.append({
            "mask": mask,
            "area": area
        })

    elements.sort(key=lambda e: e["area"])

    return np.array_split(elements, 3)


def ai_worker():
    global latest_result

    previous = None

    while running:
        with lock:
            frame = latest_frame

        if frame is None or frame is previous:
            time.sleep(0.01)
            continue

        previous = frame
        groups = segment_frame(frame)

        with lock:
            latest_result = (frame, groups)


def main():
    global latest_frame, running

    cap = cv2.VideoCapture(0)

    worker = threading.Thread(target=ai_worker, daemon=True)
    worker.start()

    start = None

    try:
        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                break

            with lock:
                latest_frame = frame
                result = latest_result

            isolated = np.zeros_like(frame)

            if result is not None:

                if start is None:
                    start = time.monotonic()

                elapsed = time.monotonic() - start
                stage = min(int(elapsed / 0.25), 7)

                if stage == 7:
                    isolated = frame

                else:
                    analyzed_frame, groups = result

                    binary_mask = np.zeros(
                        analyzed_frame.shape[:2],
                        dtype=np.uint8
                    )

                    for group in groups[:stage]:
                        for element in group:
                            binary_mask[element["mask"]] = 255

                    isolated = cv2.bitwise_and(
                        analyzed_frame,
                        analyzed_frame,
                        mask=binary_mask
                    )

            cv2.imshow("Mask2Former", isolated)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("r"):
                start = None

    finally:
        running = False
        cap.release()
        cv2.destroyAllWindows()
        worker.join()


if __name__ == "__main__":
    main()