# Vision Reveal Lab

Exploring computer vision through live webcam segmentation with Python, OpenCV and Ultralytics. This is a learning experiment focused on understanding the differences between YOLO, SAM and FastSAM.

## YOLO — Instance Segmentation

YOLO detects objects belonging to its trained classes and predicts a pixel-level mask for each instance. With tracking enabled, objects also receive IDs across frames.

![YOLO outputs](assets/yolo.png)

**Displayed:** bounding boxes, class names, confidence scores, tracking IDs and masks.

[Segmentation documentation](https://docs.ultralytics.com/tasks/segment/) · [Tracking documentation](https://docs.ultralytics.com/modes/track/)

## SAM 2.1 — Segment Anything

SAM generates masks from spatial prompts or automatically proposes regions. It does not need to assign semantic class names. This demo uses automatic mask generation on webcam frames.

![SAM workflow](assets/sam.png)

[Official SAM 2 documentation](https://docs.ultralytics.com/models/sam-2/)

## FastSAM — Fast Segment Anything

FastSAM uses a YOLO-based instance segmentation architecture to propose regions, with optional prompt-based selection. The webcam demo uses everything mode to display candidate masks without semantic labels.

![FastSAM workflow](assets/fastsam.png)

[Official FastSAM documentation](https://docs.ultralytics.com/models/fast-sam/)

## Comparison

| Feature | YOLO26n-seg | SAM 2.1 tiny | FastSAM-s |
|---|---|---|---|
| Instance masks | Yes | Yes | Yes |
| Semantic class names | Yes | No | No |
| Detection boxes | Yes | Mask-derived | Yes |
| Object confidence | Class confidence | Mask quality estimates | Proposal confidence |
| Tracking IDs in this demo | Yes | No | No |
| Prompt-based mask selection | No | Yes | Yes |
| Checkpoint | `yolo26n-seg.pt` | `sam2.1_t.pt` | `FastSAM-s.pt` |

*Images are official examples from Ultralytics documentation, linked above; they are not outputs of this repository. Model coverage and speed depend on the scene and hardware.*

## Getting started

Requirements: Python, [uv](https://docs.astral.sh/uv/), OpenCV, a webcam and a graphical desktop.

```bash
git clone https://github.com/UnnamedForNow-crypto/vision-reveal-lab.git
cd vision-reveal-lab
uv sync
make run
```

Select YOLO, SAM or FastSAM, or run a script directly:

```bash
uv run python src/from_YOLO.py
uv run python src/from_SAM.py
uv run python src/from_FASTSAM.py
```

Place the three checkpoints in `models/` if they are not already available. Press **Q** to close the webcam window.

## Project structure

```text
vision-reveal-lab/
├── assets/
├── models/
├── src/
│   ├── from_YOLO.py
│   ├── from_SAM.py
│   └── from_FASTSAM.py
├── Makefile
├── pyproject.toml
└── README.md
```
