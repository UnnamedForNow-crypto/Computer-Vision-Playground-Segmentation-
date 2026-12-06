if __name__ == "__main__":
    from transformers import AutoImageProcessor
    from transformers import Mask2FormerForUniversalSegmentation
    import cv2
    import torch
    import numpy as np

    name = "facebook/mask2former-swin-tiny-coco-panoptic"

    processor = AutoImageProcessor.from_pretrained(name)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(name)
    model.eval()

    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        inputs = processor(images=rgb, return_tensors="pt")
        print(inputs.keys())
        print(inputs["pixel_values"].shape)

        with torch.inference_mode():
            outputs = model(**inputs)
            
        print(outputs.keys())
        print(outputs.class_queries_logits.shape)
        print(outputs.masks_queries_logits.shape)

        result = processor.post_process_panoptic_segmentation(
            outputs,
            target_sizes=[frame.shape[:2]]
        )[0]

        print(result.keys())
        print(result["segmentation"].shape)
        print(result["segments_info"])

        for segment in result["segments_info"]:
            print(
                segment["id"],
                model.config.id2label[segment["label_id"]],
                segment["score"]
            )

        segmentation = result["segmentation"].cpu().numpy()

        mask = segmentation == 1

        binary_mask = mask.astype(np.uint8) * 255

        isolated = cv2.bitwise_and(frame, frame, mask=binary_mask)

        cv2.imshow("Isolated", isolated)
        cv2.waitKey(0)
        break

    cap.release()