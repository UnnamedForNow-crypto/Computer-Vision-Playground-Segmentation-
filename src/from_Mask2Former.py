"""Explore panoptic segmentation of objects and background with Mask2Former."""

import cv2
import torch
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

from reveal import run_reveal


def main():
    name = "facebook/mask2former-swin-tiny-coco-panoptic"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(name)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(name)
    model.to(device).eval()

    def segment(frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
            result = processor.post_process_panoptic_segmentation(
                outputs, target_sizes=[frame.shape[:2]],
                label_ids_to_fuse=set()
            )[0]
        segmentation = result["segmentation"].cpu().numpy()
        return [
            segmentation == segment["id"]
            for segment in result["segments_info"]
        ]

    run_reveal(segment, "Mask2Former", full_scene=True)


if __name__ == "__main__":
    main()
