"""Run a webcam reveal without blocking the display during model inference."""

import threading
import time

import cv2
import numpy as np


def run_reveal(segment, title, full_scene=False, delay=0.25):
    """Reveal three cumulative groups, then keep showing the live result."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open webcam 0")

    lock = threading.Lock()
    stop = threading.Event()
    latest_frame = None
    latest_result = None
    error = None

    def worker():
        nonlocal latest_result, error
        previous = None
        while not stop.is_set():
            with lock:
                frame = latest_frame
            if frame is None or frame is previous:
                stop.wait(0.01)
                continue
            previous = frame
            try:
                masks = segment(frame)
                masks.sort(key=np.count_nonzero)
                groups = np.array_split(np.arange(len(masks)), 3)
                combined = np.zeros(frame.shape[:2], dtype=np.uint8)
                layers = []
                for group in groups:
                    for i in group:
                        combined[masks[i]] = 255
                    layers.append(combined.copy())
                with lock:
                    latest_result = (frame, layers)
            except Exception as exc:
                with lock:
                    error = exc
                return

    thread = threading.Thread(target=worker)
    thread.start()
    start = None
    snapshot = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            with lock:
                latest_frame = frame
                result = latest_result
                failure = error
            if failure is not None:
                raise RuntimeError("Segmentation failed") from failure

            image = np.zeros_like(frame)
            if result is not None:
                if start is None:
                    start = time.monotonic()
                    snapshot = result
                stage = min(int((time.monotonic() - start) / delay), 3)
                if stage == 3 and full_scene:
                    image = frame
                elif stage:
                    # Use one matching frame/mask pair during the reveal.
                    source, layers = snapshot if stage < 3 else result
                    image = cv2.bitwise_and(source, source, mask=layers[stage - 1])

            cv2.imshow(title, image)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                start = None
    finally:
        stop.set()
        cap.release()
        cv2.destroyAllWindows()
        thread.join()


def ultralytics_masks(result, shape):
    """Convert predicted raster masks directly to image-sized boolean masks."""
    if result.masks is None:
        return []
    height, width = shape
    masks = result.masks.data.cpu().numpy()
    return [
        cv2.resize(mask.astype(np.float32), (width, height),
                   interpolation=cv2.INTER_NEAREST) > 0.5
        for mask in masks
    ]
